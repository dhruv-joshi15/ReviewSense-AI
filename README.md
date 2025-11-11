# ReviewSense AI — LLM Prompting + Fine-Tuned Classifier + Robustness & Domain Shift Analysis

ReviewSense AI is a full-stack applied ML/LLM project combining:
- Zero-shot & few-shot prompting  
- Chain-of-thought vs direct comparison  
- Multi-objective AI assistant with LLM-as-judge  
- Fine-tuning a sentiment classifier (DistilBERT)  
- Domain shift analysis (Yelp → Amazon / IMDB)  
- Robustness testing (typos, emoji noise, negation)

This project is structured and reproducible, suitable for portfolio and applied AI engineering demonstrations.

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env     # Add OpenAI API key if running prompting
