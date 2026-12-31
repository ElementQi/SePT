# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os

import torch
import torch.distributed as dist

from recipe.sept.core_utils import compute_global_token_mean_nll
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_id
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import rearrange_micro_batches
from verl.workers.actor import DataParallelPPOActor

__all__ = ["SePTDataParallelPPOActor"]


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _response_mask(batch, multi_turn):
    key = "loss_mask" if multi_turn else "attention_mask"
    return batch[key][:, -batch["responses"].size(1):]


def _aggregate(values, mask, mode, global_mean):
    if global_mean:
        # Keep the numerator even for an entirely masked microbatch.
        dtype = torch.promote_types(values.dtype, torch.float32)
        return (values * mask).sum(dtype=dtype)
    return agg_loss(loss_mat=values, loss_mask=mask, loss_agg_mode=mode)


class SePTDataParallelPPOActor(DataParallelPPOActor):
    # The worker supplies the DP group when Ulysses replicates inputs across SP ranks.
    dp_group = None

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        multi_turn = data.meta_info.get("multi_turn", False)
        loss_agg_mode = self.config.loss_agg_mode
        scope = self.config.get("token_mean_scope", "minibatch")
        if scope not in {"minibatch", "microbatch"}:
            raise ValueError(f"Unsupported token_mean_scope: {scope}")
        # Local normalization uses verl's masked mean before gradient accumulation.
        global_mean = loss_agg_mode == "token-mean" and scope == "minibatch"
        policy_loss_type = str(self.config.get("policy_loss_type", "cross_entropy")).lower()
        if policy_loss_type not in {"cross_entropy", "entropy_minimization"}:
            raise ValueError(f"Unsupported policy_loss_type: {policy_loss_type}")
        calculate_entropy = policy_loss_type == "entropy_minimization"
        entropy_loss_coeff = float(self.config.get("entropy_loss_coeff", 1.0))
        dp_size = dist.get_world_size(self.dp_group) if global_mean and dist.is_initialized() else 1

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for _ in range(self.config.ppo_epochs):
            for mini_batch in dataloader:
                if global_mean:
                    tensors = mini_batch.batch if has_multi_modal_inputs else mini_batch
                    token_count = _response_mask(tensors, multi_turn).sum(dtype=torch.int64).to(get_device_id())
                    if dp_size > 1:
                        dist.all_reduce(token_count, op=dist.ReduceOp.SUM, group=self.dp_group)
                    global_tokens = token_count.item()
                    metric_sums = {}

                # split batch into micro_batches
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    # Support all hardwares
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_device_id()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_device_id())  # actor device is cpu when using offload
                    response_mask = _response_mask(data, multi_turn)
                    entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy)

                    cross_entropy_loss = _aggregate(-log_prob, response_mask, loss_agg_mode, global_mean)
                    policy_loss = cross_entropy_loss
                    values = {"actor/cross_entropy_loss": cross_entropy_loss.detach()}
                    if calculate_entropy:
                        entropy_loss = _aggregate(entropy, response_mask, loss_agg_mode, global_mean)
                        policy_loss = entropy_loss * entropy_loss_coeff
                        values["actor/entropy_loss"] = entropy_loss.detach()

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = _aggregate(kld, response_mask, loss_agg_mode, global_mean)
                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        if global_mean:
                            values["actor/kl_loss"] = kl_loss.detach()
                        else:
                            metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    values["actor/pg_loss"] = policy_loss.detach()
                    if global_mean:
                        # Use one denominator across ranks and cancel FSDP's gradient averaging.
                        loss = dp_size * compute_global_token_mean_nll(policy_loss, global_tokens)
                        for key, value in values.items():
                            metric_sums[key] = metric_sums.get(key, 0) + value
                    elif self.config.use_dynamic_bsz:
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    if not global_mean:
                        num_tokens = response_mask.sum()
                        nll = -(log_prob.detach() * response_mask).sum()
                        values["actor/perplexity"] = (nll / num_tokens).exp() if num_tokens > 0 else nll.new_zeros(())
                        append_to_dict(metrics, {key: value.item() for key, value in values.items()})

                if global_mean:
                    # Log one global mean per update, independent of the microbatch partition.
                    totals = torch.stack(list(metric_sums.values()))
                    if dp_size > 1:
                        dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=self.dp_group)
                    means = dict(zip(metric_sums, totals / global_tokens))
                    means["actor/perplexity"] = means["actor/cross_entropy_loss"].exp()
                    append_to_dict(metrics, {key: value.item() for key, value in means.items()})

                grad_norm = self._optimizer_step()
                data = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, data)
        self.actor_optimizer.zero_grad()
        return metrics
