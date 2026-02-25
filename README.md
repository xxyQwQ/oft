<h1 align="center">Orthogonal Finetuning for Large Language Models</h1>
<p align="center">Homework of AIST5030 Generative Artificial Intelligence, Spring 2026, CUHK</p>

![teaser](assets/teaser.png)

## ⚙️ Installation

Install the required dependencies:
```bash
pip install -r requirements.txt
```

## 🚀 Training

Train with LoRA and OFT settings:
```bash
python trainer.py exp_name=train-lora method=lora
python trainer.py exp_name=train-oft method=oft
```

## 📊 Evaluation

Evaluate the models on different benchmarks:
```bash
python evaluator.py exp_name=evaluate-qwen dataset=humaneval evaluator.model_path=Qwen/Qwen2.5-3B
python evaluator.py exp_name=evaluate-qwen dataset=mbpp evaluator.model_path=Qwen/Qwen2.5-3B

python evaluator.py exp_name=evaluate-lora dataset=humaneval evaluator.model_path=saves/train-lora/model
python evaluator.py exp_name=evaluate-lora dataset=mbpp evaluator.model_path=saves/train-lora/model

python evaluator.py exp_name=evaluate-oft dataset=humaneval evaluator.model_path=saves/train-oft/model
python evaluator.py exp_name=evaluate-oft dataset=mbpp evaluator.model_path=saves/train-oft/model
```
