import os
import json

import hydra
from vllm import LLM, SamplingParams
from omegaconf import DictConfig, OmegaConf

from utils.dataset import create_dataset
from utils.verifier import verify_answer


@hydra.main(version_base=None, config_path="configs", config_name="evaluator")
def main(cfg: DictConfig) -> None:
    print("========== Evaluator ==========")
    print(OmegaConf.to_yaml(cfg))

    os.makedirs(cfg.save_path, exist_ok=True)
    model = LLM(model=cfg.evaluator.model_path)
    print(f"[Model] {model}")
    dataset = create_dataset(cfg.dataset.name, config=cfg.dataset.parameters)
    print(f"[Dataset] {dataset}")
    sampling_params = SamplingParams(
        temperature=cfg.evaluator.temperature,
        max_tokens=cfg.evaluator.max_tokens
    )
    print(f"[Sampling] {sampling_params}")

    prompts, responses, checkers = [], [], []
    for example in dataset:
        prompts.append(example["prompt"])
        checkers.append(example["checker"])
    outputs = model.generate(prompts, sampling_params)
    for output in outputs:
        responses.append(output.outputs[0].text)

    result = {"total": len(prompts), "formatted": 0, "correct": 0, "accuracy": 0.0, "results": []}
    for prompt, response, checker in zip(prompts, responses, checkers):
        verifier = verify_answer(response, checker)
        if verifier["formatted"]:
            result["formatted"] += 1
        if verifier["correct"]:
            result["correct"] += 1
        result["results"].append({
            "prompt": prompt,
            "response": response,
            "checker": checker,
            "verifier": verifier,
        })
    result["accuracy"] = result["correct"] / result["total"]
    print(f"[Result] Accuracy: {result['accuracy']}")

    result_path = os.path.join(cfg.save_path, f"{cfg.dataset.name}.json")
    with open(result_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=4)
    print("========== Completed ==========")


if __name__ == "__main__":
    main()
