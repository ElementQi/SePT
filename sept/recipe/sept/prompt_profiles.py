"""Single-question math prompts used by the Table 1 launchers."""

import sys
from pathlib import Path

from recipe.sept.core_utils import MODEL_PROFILES

BOXED = r"Please reason step by step, and put your final answer within \boxed{}."
# Input is the unmodified question from data/. Keep the final newline inside
# the expression in SimpleRLZoo, since Jinja strips a trailing literal newline.
TEMPLATES = {
    "simplerlzoo": """Question:
{{ messages[0].content }}
Answer:
Let's think step by step.{{ '\\n' }}""",
    "qwen_math": (
        "<|im_start|>system\n" + BOXED + "<|im_end|>\n"
        "<|im_start|>user\n{{ messages[0].content }}<|im_end|>\n<|im_start|>assistant{{ '\\n' }}"
    ),
    "omit_date_and_knowledge_cutoff": (
        "{{ bos_token }}<|start_header_id|>system<|end_header_id|>\n\n" + BOXED + "<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n{{ messages[0].content | trim }}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>{{ '\\n\\n' }}"
    ),
    "deepseek_math": "{{ bos_token }}" + BOXED + "\n\nUser: {{ messages[0].content }}\n\nAssistant:",
}


def apply_prompt_profile(tokenizer, profile):
    """Set the task template in memory, leaving the original tokenizer files intact."""
    if profile:
        template = MODEL_PROFILES[profile]["template"]
        if template in TEMPLATES:
            tokenizer.chat_template = TEMPLATES[template]


def resolve_profile(model_path, requested="auto"):
    """Match exact model names or use an explicit profile for renamed checkpoints."""
    if requested != "auto":
        if requested == "none":
            return None
        if requested not in MODEL_PROFILES:
            raise ValueError(f"Unknown MODEL_PROFILE {requested!r}. Choose from {', '.join(MODEL_PROFILES)}")
        return requested

    name = Path(model_path).name.lower()
    aliases = {
        "deepseek-math-7b-base": "DeepSeek-Math-7B",
        "meta-llama-3.1-8b": "Llama-3.1-8B",
        "meta-llama-3.1-8b-instruct": "Llama-3.1-8B-Instruct",
    }
    return aliases.get(name) or next((key for key in MODEL_PROFILES if key.lower() == name), None)


if __name__ == "__main__":
    # The shared shell launcher reads whitespace-free values.
    try:
        name = resolve_profile(*sys.argv[1:])
    except ValueError as error:
        raise SystemExit(str(error)) from None
    profile = MODEL_PROFILES.get(name, {})
    user_boxed = profile.get("prompt_role") == "user" and profile.get("answer_format") == "boxed"
    directory = "data_user_reasoning" if user_boxed else "data"
    print(name or "null", directory, profile.get("tau_s_start", 0.6), profile.get("answer_format", "default"))
