"""Match the prompt and answer verifier for training validation and evaluation."""

from pathlib import Path

from recipe.sept.core_utils import MODEL_PROFILES
from recipe.sept.prompt_profiles import apply_prompt_profile


def profile_scorer(profile, custom=None):
    """Keep the default boxed scorer or an explicitly configured custom scorer."""
    if not profile or (custom and custom.get("path")):
        return None
    if MODEL_PROFILES[profile]["answer_format"] == "unrestricted":
        return {"path": str(Path(__file__).resolve()), "name": "compute_score"}
    return None


def apply_math_profile(config, tokenizer):
    profile = config.data.get("model_profile")
    apply_prompt_profile(tokenizer, profile)
    scorer = profile_scorer(profile, config.get("custom_reward_function"))
    if scorer:
        from omegaconf import OmegaConf

        # Asynchronous scoring workers rebuild their reward manager from this config.
        OmegaConf.update(config, "custom_reward_function", scorer, force_add=True)


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """Give Math-Verify the full response, including answers outside a box."""
    from verl.utils.reward_score.math_verify import compute_score as verify

    return verify(solution_str, ground_truth)
