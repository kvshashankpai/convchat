# 🤖 Conversational AI Chatbot — From Scratch

A complete pipeline to **train**, **fine-tune**, **evaluate**, and **run** a conversational AI chatbot, inspired by the paper *"Conversational AI: Chatbots"* (Meshram et al., 2021).

---

## 📁 Project Structure

```
chatbot/
├── config.py           # All hyperparameters & settings
├── data_prep.py        # Data loading, cleaning, tokenization
├── model.py            # GPT-style Transformer (from scratch)
├── train.py            # Full training loop
├── finetune.py         # LoRA / full fine-tuning
├── evaluate.py         # Perplexity, BLEU, ROUGE, Distinct-N
├── chat.py             # CLI & Gradio web UI inference
├── plot_results.py     # Training curves & metric plots
├── run_pipeline.py     # One-command pipeline runner
├── requirements.txt    # Dependencies
├── data/
│   ├── raw/            # Place your custom data here
│   └── processed/      # Auto-generated train/val/test splits
├── models/             # Saved fine-tuned models
├── checkpoints/        # Training checkpoints
└── logs/               # Training history, eval results
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Choose your training mode

#### Option A — Fine-tune DialoGPT with LoRA (recommended, fastest)
```bash
python run_pipeline.py --mode finetune --model microsoft/DialoGPT-medium --lora
```

#### Option B — Train a GPT from scratch
```bash
python run_pipeline.py --mode train_scratch
```

#### Option C — Use your own conversation data
```bash
# CSV with columns: input, response
python run_pipeline.py --mode finetune \
    --source custom \
    --custom_path data/raw/my_conversations.csv

# JSON format: [{"input": "...", "response": "..."}, ...]
python run_pipeline.py --mode finetune \
    --source custom \
    --custom_path data/raw/dialogs.json \
    --file_type json
```

---

## 🔧 Step-by-Step

### Step 1 — Prepare Data
```bash
# DailyDialog (auto-downloads ~13k conversations)
python data_prep.py --source daily_dialog

# Custom CSV
python data_prep.py --source custom --custom_path data/raw/chats.csv
```

### Step 2A — Train from Scratch
```bash
python train.py --source daily_dialog

# Resume interrupted training
python train.py --resume
```

### Step 2B — Fine-tune with LoRA
```bash
python finetune.py --model microsoft/DialoGPT-medium
python finetune.py --model microsoft/DialoGPT-small      # lighter
python finetune.py --model microsoft/DialoGPT-large       # heavier

# Full fine-tune (no LoRA, needs more VRAM)
python finetune.py --model microsoft/DialoGPT-medium --full_finetune

# Merge LoRA adapters into base model for deployment
python finetune.py --model microsoft/DialoGPT-medium --merge_lora
```

### Step 3 — Evaluate
```bash
# Evaluate from-scratch model
python evaluate.py --checkpoint checkpoints/checkpoint_best

# Evaluate fine-tuned LoRA model
python evaluate.py --checkpoint models/finetuned --lora

# Evaluate merged model
python evaluate.py --checkpoint models/finetuned_merged
```

Metrics reported:
| Metric        | Description                              |
|---------------|------------------------------------------|
| Perplexity    | How well model predicts test tokens      |
| BLEU-1/2/4    | N-gram overlap with reference responses  |
| ROUGE-L       | Longest common subsequence overlap       |
| Distinct-1/2  | Diversity of generated responses         |
| Avg length    | Average words per response               |

### Step 4 — Chat
```bash
# Terminal chat
python chat.py --checkpoint checkpoints/checkpoint_best

# Gradio web UI (opens in browser at localhost:7860)
python chat.py --checkpoint models/finetuned --lora --ui
```

---

## ⚙️ Configuration

All settings are in `config.py`. Key parameters:

```python
# ModelConfig
base_model = "microsoft/DialoGPT-medium"  # or "scratch"

# TrainingConfig
num_epochs  = 5
batch_size  = 8
learning_rate = 5e-5
fp16 = True                # mixed precision (requires CUDA)
gradient_accumulation_steps = 4

# FineTuningConfig (LoRA)
lora_r     = 16            # LoRA rank — higher = more capacity
lora_alpha = 32

# InferenceConfig
temperature = 0.7          # higher = more creative
top_p       = 0.9
repetition_penalty = 1.3
```

---

## 🏗️ Model Architecture (from scratch)

When `base_model = "scratch"`, the following architecture is built:

- **GPT-style causal language model**
- **Rotary Positional Embeddings (RoPE)** — better than fixed/learned
- **SwiGLU feed-forward** — used in LLaMA, PaLM
- **Pre-LayerNorm** — more stable training
- **Weight tying** — token embedding ↔ output projection
- **KV-cache** — fast autoregressive generation

Default: 12 layers × 12 heads × 768 dim = ~117M parameters

---

## 💡 Custom Data Format

**CSV** (`data/raw/my_data.csv`):
```csv
input,response
"Hello how are you?","I'm doing great, thanks!"
"What's the weather like?","I don't have access to weather data."
```

**JSON** (`data/raw/my_data.json`):
```json
[
  {"input": "Hello!", "response": "Hi there!"},
  {"input": "What can you do?", "response": "I can chat with you!"}
]
```

**Multi-turn JSON**:
```json
[
  {"dialog": ["Hi", "Hello!", "How are you?", "I'm great!"]},
  {"dialog": ["What's 2+2?", "It's 4.", "Thanks!", "You're welcome!"]}
]
```

---

## 🖥️ GPU Requirements

| Mode                        | Min VRAM  |
|-----------------------------|-----------|
| From scratch (small)        | 4 GB      |
| Fine-tune DialoGPT-small    | 4 GB      |
| Fine-tune DialoGPT-medium   | 8 GB      |
| Fine-tune DialoGPT-large    | 16 GB     |

Enable `fp16=True` and increase `gradient_accumulation_steps` to fit smaller GPUs.

---

## 📊 Multi-GPU Training

```bash
# DataParallel (automatic when multiple GPUs detected)
python train.py

# DDP with accelerate (recommended for >2 GPUs)
accelerate config       # configure once
accelerate launch train.py
```

---

## 📖 Paper Reference

Meshram, S., More, T., Naik, N., Kharche, S., & Megha, V.R. (2021).
*Conversational AI: Chatbots*. 2021 International Conference on Intelligent Technologies (CONIT).
DOI: 10.1109/CONIT51480.2021.9498508
