import torch
from typing import Tuple

from omegaconf import DictConfig
from transformers import AutoTokenizer, AutoModelForCausalLM


def create_model(name: str, config: DictConfig) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    if name == "qwen":
        tokenizer = AutoTokenizer.from_pretrained(config.path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(config.path, torch_dtype=torch.bfloat16)
        return tokenizer, model
    else:
        raise ValueError(f"Invalid model: {name}")
