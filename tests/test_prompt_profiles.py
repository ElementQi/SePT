"""Check rendered prompts and the shell defaults used for Table 1."""

import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import Environment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sept"))
try:
    from recipe.sept.prompt_profiles import BOXED, apply_prompt_profile, resolve_profile
finally:
    sys.path.pop(0)


def render(name, question="  1+1?  "):
    tokenizer = SimpleNamespace(chat_template="native")
    apply_prompt_profile(tokenizer, name)
    template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(tokenizer.chat_template)
    return template.render(messages=[{"role": "user", "content": question}], bos_token="<BOS>")


@pytest.mark.parametrize("name", ["Llama-3.1-8B", "DeepSeek-Math-7B"])
def test_simplerlzoo(name):
    assert render(name) == "Question:\n  1+1?  \nAnswer:\nLet's think step by step.\n"


def test_boxed_prompts():
    assert BOXED == r"Please reason step by step, and put your final answer within \boxed{}."
    assert render("Llama-3.1-8B-Instruct") == (
        f"<BOS><|start_header_id|>system<|end_header_id|>\n\n{BOXED}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n1+1?<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    assert render("DeepSeek-Math-7B-Instruct") == f"<BOS>{BOXED}\n\nUser:   1+1?  \n\nAssistant:"
    assert render("Qwen2.5-7B") == (
        f"<|im_start|>system\n{BOXED}<|im_end|>\n<|im_start|>user\n  1+1?  <|im_end|>\n<|im_start|>assistant\n"
    )
    for name in ("Qwen2.5-7B-Instruct", "Qwen2.5-Math-7B", "Phi-4-mini-Instruct", "Qwen3-8B-Base"):
        assert render(name) == "native"


def test_model_directory_override():
    assert resolve_profile("new-model") is None
    assert resolve_profile("meta-llama/Llama-3.1-8B", "none") is None
    assert resolve_profile("checkpoint", "DeepSeek-Math-7B") == "DeepSeek-Math-7B"
    with pytest.raises(ValueError):
        resolve_profile("checkpoint", "bad-profile")


@pytest.mark.parametrize("model,profile,data,tau", [
    ("deepseek-ai/deepseek-math-7b-base", "DeepSeek-Math-7B", "data", "0.9"),
    ("deepseek-ai/deepseek-math-7b-instruct", "DeepSeek-Math-7B-Instruct", "data", "0.6"),
    ("meta-llama/Llama-3.1-8B", "Llama-3.1-8B", "data", "0.9"),
    ("microsoft/Phi-4-mini-instruct", "Phi-4-mini-Instruct", "data_user_reasoning", "0.9"),
])
def test_matching_launchers(model, profile, data, tau):
    env = dict(PATH=os.environ["PATH"], DRY_RUN="1", MODEL_PATH=model, CKPT_PATH="actor", PYTHONDONTWRITEBYTECODE="1")
    for name in ("sept_1e7_dsr", "base_model_sweep", "trained_model_sweep"):
        script = ROOT / "sept/examples" / f"{name}.sh"
        args = shlex.split(subprocess.check_output(["bash", script], env=env, text=True))
        assert f"++data.model_profile={profile}" in args
        assert any(arg.startswith(f'data.val_files=["{data}/benchmarks/') for arg in args)
        if name == "sept_1e7_dsr":
            assert f"actor_rollout_ref.rollout.tau_s_annealing.start_tau={tau}" in args
            assert "trainer.total_epochs=3" in args
            assert "trainer.total_training_steps=null" in args


@pytest.mark.parametrize("recipe,scope,balance", [("0", "minibatch", "False"), ("1", "microbatch", "True")])
def test_token_mean_scope(recipe, scope, balance):
    script = ROOT / "sept/examples/sept_1e7_dsr.sh"
    env = dict(PATH=os.environ["PATH"], MODEL_PATH="Qwen/Qwen2.5-Math-7B", DRY_RUN="1",
               TABLE1_RECIPE=recipe, PYTHONDONTWRITEBYTECODE="1")
    args = shlex.split(subprocess.check_output(["bash", script], env=env, text=True))
    assert f"actor_rollout_ref.actor.token_mean_scope={scope}" in args
    assert f"trainer.balance_batch={balance}" in args
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4" in args
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=64" in args
