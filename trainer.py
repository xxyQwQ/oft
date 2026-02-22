import os

import hydra
from trl import SFTTrainer
from transformers import TrainingArguments
from omegaconf import DictConfig, OmegaConf

from utils.model import create_model
from utils.dataset import create_dataset
from utils.method import create_peft


@hydra.main(version_base=None, config_path="configs", config_name="trainer")
def main(config: DictConfig) -> None:
    print("========== Trainer ==========")
    print(OmegaConf.to_yaml(config))

    os.makedirs(config.save_path, exist_ok=True)
    os.environ["WANDB_API_KEY"] = config.wandb.api_key
    os.environ["WANDB_MODE"] = config.wandb.mode
    os.environ["WANDB_DIR"] = config.wandb.dir
    os.environ["WANDB_ENTITY"] = config.wandb.entity
    os.environ["WANDB_PROJECT"] = config.wandb.project

    tokenizer, model = create_model(config.model.name, config.model.parameters)
    print(f"[Model] {model}")
    dataset = create_dataset(config.dataset.name, config.dataset.parameters)
    print(f"[Dataset] {dataset}")
    peft_config = create_peft(config.method.name, config.method.parameters)
    print(f"[Peft] {peft_config}")

    trainer = SFTTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=config.trainer.output_dir,
            per_device_train_batch_size=config.trainer.batch_size,
            num_train_epochs=config.trainer.num_epochs,
            learning_rate=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay,
            gradient_accumulation_steps=config.trainer.grad_accum,
            bf16=True,
            logging_strategy="steps",
            logging_steps=1,
            logging_first_step=True,
            report_to="wandb",
            run_name=config.wandb.name,
            eval_strategy="no",
            save_strategy="no"
        ),
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config
    )
    trainer.train()

    model_path = f"{config.save_path}/model"
    tokenizer.save_pretrained(model_path)
    model = trainer.model.merge_and_unload()
    model.save_pretrained(model_path)
    print("========== Completed ==========")


if __name__ == "__main__":
    main()
