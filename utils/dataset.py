from copy import deepcopy
from typing import Dict, Any

from omegaconf import DictConfig
from datasets import Dataset, load_dataset


def process_kodcode(example: Dict[str, Any]) -> Dict[str, Any]:
    conversations = example["conversations"]
    messages = [
        {"role": "user", "content": conversations[0]["value"]},
        {"role": "assistant", "content": conversations[1]["value"]}
    ]
    return {"messages": deepcopy(messages)}


def process_humaneval(example: Dict[str, Any]) -> Dict[str, Any]:
    prompt = f"Read the following function signature and docstring, and fully implement the function described.\n\n{example['prompt']}\n\nProvide your Python code to solve the problem. The code should be enclosed within ```python and ``` tags, e.g.,\n```python\ndef function():\n    pass\n```"
    checker = f"{example['test']}\n\ncheck({example['entry_point']})"
    return {"prompt": deepcopy(prompt), "checker": deepcopy(checker)}


def process_mbpp(example: Dict[str, Any]) -> Dict[str, Any]:
    tests = example["test_list"]
    hint = ""
    for index, test in enumerate(tests):
        hint += f"({index + 1}) {test}\n"
    prompt = f"{example['text']}\n\nYour solution should pass the following test cases:\n{hint}\n\nProvide your Python code to solve the problem. The code should be enclosed within ```python and ``` tags, e.g.,\n```python\ndef function():\n    pass\n```"
    checker = "\n".join(tests)
    return {"prompt": deepcopy(prompt), "checker": deepcopy(checker)}


def create_dataset(name: str, config: DictConfig) -> Dataset:
    if name == "kodcode":
        dataset: Dataset = load_dataset(config.path, split=config.split)
        dataset = dataset.filter(lambda example: example["gpt_difficulty"] == "medium")
        dataset = dataset.select(range(config.num_samples))
        dataset = dataset.map(process_kodcode, remove_columns=dataset.column_names)
        return dataset
    elif name == "humaneval":
        dataset: Dataset = load_dataset(config.path, split=config.split)
        dataset = dataset.map(process_humaneval, remove_columns=dataset.column_names)
        return dataset
    elif name == "mbpp":
        dataset = load_dataset(config.path, split=config.split)
        dataset = dataset.map(process_mbpp, remove_columns=dataset.column_names)
        return dataset
    else:
        raise ValueError(f"Invalid dataset: {name}")
