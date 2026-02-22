from omegaconf import DictConfig
from peft import PeftConfig, LoraConfig, OFTConfig


def create_peft(name: str, config: DictConfig) -> PeftConfig:
    if name == "lora":
        return LoraConfig(
            task_type=config.task_type,
            r=config.r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.target_modules
        )
    elif name == "oft":
        return OFTConfig(
            task_type=config.task_type,
            oft_block_size=config.oft_block_size,
            module_dropout=config.module_dropout,
            target_modules=config.target_modules,
            use_cayley_neumann=config.use_cayley_neumann
        )
    else:
        raise ValueError(f"Invalid method: {name}")
