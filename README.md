# ReviewSense AI — LLM Prompting + Fine-Tuned Classifier + Robustness & Domain Shift Analysis

ReviewSense AI is a full-stack applied ML/LLM project combining:
- Zero-shot & few-shot prompting  
- Chain-of-thought vs direct comparison  
- Multi-objective AI assistant with LLM-as-judge  
- Fine-tuning a sentiment classifier (DistilBERT)  
- Domain shift analysis (Yelp → Amazon / IMDB)  
- Robustness testing (typos, emoji noise, negation)

This project is structured and reproducible, suitable for portfolio and applied AI engineering demonstrations.

# Project Structure

ReviewSense-AI/
│
├── outputs/                 # Logged experiment runs
│   ├── prompt_runs.csv
│   ├── assistant_runs.csv
│   ├── prompt_metrics.json
│   ├── assistant_metrics.json
│   ├── domain_shift.json
│   ├── robustness.json
│   └── ...
│
├── prompts/                 # System, few-shot, and CoT prompts
│
├── report/                  # Final written report + screenshots
│
├── src/
│   ├── data.py              # Dataset loaders and preprocessing
│   ├── eval_json.py         # JSON schema validator for LLM outputs
│   ├── evaluate.py          # Post-training evaluation pipeline
│   ├── finetune.py          # DistilBERT fine-tuning script
│   ├── llm_client.py        # Wrapper for OpenAI, HF, and Anthropic models
│   ├── prompts.py           # Prompt templates for all tasks
│   ├── robustness.py        # Typo, emoji, and negation robustness tests
│   ├── run_prompting.py     # Zero-shot / few-shot / CoT prompting module
│   ├── run_assistant.py     # Assistant-feedback generation evaluator
│   └── utils.py
│
├── requirements.txt
├── .gitignore
└── README.md

# Installation
1. Clone the repository

git clone https://github.com/dhruv-joshi15/ReviewSense-AI.git

cd ReviewSense-AI

2. Create and activate a virtual environment

python3 -m venv venv

source venv/bin/activate

3. Install dependencies

pip install -r requirements.txt

# Running Experiments

1. Prompting (Zero-Shot, Few-Shot, CoT)

python -m src.run_prompting --provider hf --model Qwen/Qwen2.5-0.5B-Instruct --subset 200

Optional CoT comparison:

python -m src.run_prompting --provider hf --model Qwen/Qwen2.5-0.5B-Instruct --subset 200 --compare_cot

Outputs are stored in:

outputs/prompt_runs.csv
outputs/prompt_metrics.json


2. Assistant Feedback Evaluation

python -m src.run_assistant --provider hf --model Qwen/Qwen2.5-0.5B-Instruct --subset 200

This generates scores for:

Faithfulness
Actionability

Saved in:

outputs/assistant_metrics.json


3. Fine-Tuning

This uses DistilBERT on a supervised sentiment dataset.

python -m src.finetune --epochs 1 --subset 3000

Model checkpoint and logs are saved inside:
outputs/hf_model/


4. Post-Training Evaluation

Evaluates the fine-tuned model across multiple datasets:

Yelp Reviews
Amazon Polarity
IMDB (mapped to 5-class format)

Run:

python -m src.evaluate --subset 3000

Outputs saved in:
outputs/domain_shift.json


5. Robustness Testing

python -m src.robustness --subset 200

Results saved in:
outputs/robustness.json


# Key Features of This Project

Unified LLM Client Layer
A single interface to switch between OpenAI, Anthropic, and HuggingFace models without modifying core logic.

Consistent JSON-safe Prompting
Prompts enforce structured outputs and support schema validation.

Reproducible Evaluation Pipeline
All metrics (accuracy, macro-F1, JSON compliance, robustness) are logged automatically.

Lightweight Local Model Option
The pipeline supports extremely small HuggingFace models, enabling experimentation without requiring GPUs or paid APIs.

Modular, Extensible Design
Any model, dataset, or prompt strategy can be plugged in with minimal changes.


# Report

The project includes a detailed research-style write-up covering:

Prompt engineering experiments

Output quality analysis

Model drift across domains

Assistant alignment metrics

Fine-tuning results

Robustness performance

Limitations and future improvements


# Limitations
This project is intentionally lightweight to allow experimentation on local hardware. As a result:

Small HuggingFace models have lower classification accuracy compared to API-scale models.
Chain-of-Thought with compact models has limited structural consistency.
Zero-shot baselines are constrained by model capacity.
Robustness performance varies significantly across perturbations.
These limitations are discussed in the report, along with approaches to improve them.


