"""Use the same math prompt in verl's GRPO and offline SFT entry points."""

from recipe.sept.prompt_profiles import apply_prompt_profile
from verl.utils.dataset import RLHFDataset, SFTDataset


class MathRLDataset(RLHFDataset):
    def __init__(self, data_files, tokenizer, config, processor=None):
        apply_prompt_profile(tokenizer, config.model_profile)
        super().__init__(data_files=data_files, tokenizer=tokenizer, config=config, processor=processor)


class MathSFTDataset(SFTDataset):
    def __init__(self, parquet_files, tokenizer, config):
        apply_prompt_profile(tokenizer, config.model_profile)
        super().__init__(parquet_files=parquet_files, tokenizer=tokenizer, config=config)
