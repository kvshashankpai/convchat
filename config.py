# config.py — Central configuration for the large-scale chatbot project
# Architecture: ~350M (default) | ~770M (large) | ~1.3B (xl) — all from scratch
# Dataset: OpenAssistant oasst1 + BlendedSkillTalk (conversation quality)
#          + RedPajama-1T-Sample (massive pretraining volume)
#
# To switch model size:
#   MODEL_SIZE=xl python train.py
#   MODEL_SIZE=large python train.py
#   MODEL_SIZE=medium python train.py   (default)
#   MODEL_SIZE=small python train.py    (original 117M)

import os
from dataclasses import dataclass, field
from typing import Optional, List


# ── Model size presets ────────────────────────────────────────────────────────
# Name     n_embd  n_layer  n_head  n_kv_head  n_positions  ~params
# small      768     12       12       12         1024        ~117M  (original)
# medium    1024     24       16        8         2048        ~350M  (default)
# large     1280     36       20       10         2048        ~770M
# xl        1600     48       25       25         4096        ~1.3B
# -----------------------------------------------------------------------------
MODEL_SIZE = os.environ.get("MODEL_SIZE", "medium")

_SIZE_PRESETS = {
    "small":  dict(n_embd=768,  n_layer=12, n_head=12, n_kv_head=12, n_positions=1024),
    "medium": dict(n_embd=1024, n_layer=24, n_head=16, n_kv_head=8,  n_positions=2048),
    "large":  dict(n_embd=1280, n_layer=36, n_head=20, n_kv_head=10, n_positions=2048),
    "xl":     dict(n_embd=1600, n_layer=48, n_head=25, n_kv_head=25, n_positions=4096),
}

_preset = _SIZE_PRESETS.get(MODEL_SIZE, _SIZE_PRESETS["medium"])


@dataclass
class DataConfig:
    """Dataset and preprocessing configuration."""
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    train_file: str = "data/processed/train.json"
    val_file: str = "data/processed/val.json"
    test_file: str = "data/processed/test.json"

    # ── Dataset source ─────────────────────────────────────────────────────
    # "oasst1"       → OpenAssistant/oasst1          (~161K messages, highest quality)
    # "blended"      → blended_skill_talk             (~76K dialogues)
    # "redpajama"    → RedPajama-1T-Sample            (~1B tokens, pretraining scale)
    # "combined"     → oasst1 + blended_skill_talk    (recommended for chat fine-tuning)
    # "daily_dialog" → legacy DailyDialog             (~103K pairs, small)
    # "custom"       → your own CSV/JSON
    default_source: str = "combined"

    # Tokenizer
    tokenizer_name: str = "gpt2"         # GPT-2 BPE tokenizer, vocab=50257
    max_seq_length: int = 1024           # packed sequence length for causal LM
    max_input_length: int = 512
    max_target_length: int = 512
    pad_token: str = "<pad>"
    bos_token: str = "<bos>"
    eos_token: str = "<eos>"
    sep_token: str = "<sep>"

    # Splits
    train_ratio: float = 0.90
    val_ratio: float = 0.05
    test_ratio: float = 0.05

    # RedPajama streaming (avoids loading 300GB into RAM)
    redpajama_max_samples: int = 500_000   # 500K samples ≈ ~500M tokens


@dataclass
class ModelConfig:
    """Transformer model architecture — scales with MODEL_SIZE env var."""
    base_model: str = "scratch"
    model_type: str = "scratch"

    # Architecture (from preset)
    vocab_size: int = 50257
    n_embd: int = _preset["n_embd"]
    n_layer: int = _preset["n_layer"]
    n_head: int = _preset["n_head"]
    n_kv_head: int = _preset["n_kv_head"]   # Group-Query Attention (GQA)
    n_positions: int = _preset["n_positions"]
    dropout: float = 0.0                     # 0.0 for large models; use weight decay
    layer_norm_epsilon: float = 1e-5

    # Paths
    model_dir: str = "models"
    checkpoint_dir: str = "checkpoints"


@dataclass
class TrainingConfig:
    """Training hyperparameters — tuned for GPU large-model training."""
    output_dir: str = "checkpoints"
    num_epochs: int = 3
    batch_size: int = 4                      # per-GPU micro-batch
    eval_batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 2000
    max_grad_norm: float = 1.0

    lr_scheduler_type: str = "cosine"

    # Logging & checkpointing
    logging_steps: int = 25
    eval_steps: int = 500
    save_steps: int = 1000
    save_total_limit: int = 3

    # Mixed precision — BF16 preferred on Ampere+ (A100, 3090, 4090)
    # set fp16=True / bf16=False if on older GPUs (V100, T4)
    fp16: bool = False
    bf16: bool = True

    # Gradient accumulation: effective_batch = batch_size * grad_accum * n_gpus
    gradient_accumulation_steps: int = 16   # effective batch = 64 on 1 GPU

    # Memory-saving features
    gradient_checkpointing: bool = True     # trade compute for memory
    use_flash_attention: bool = True        # requires: pip install flash-attn

    # Sequence packing — fill each training sequence to max_seq_length
    # avoids wasted compute on short padded sequences
    pack_sequences: bool = True

    # Early stopping
    early_stopping_patience: int = 8

    # W&B logging
    use_wandb: bool = False
    wandb_project: str = "chatbot-large-scratch"

    seed: int = 42


@dataclass
class FineTuningConfig:
    """LoRA / PEFT fine-tuning configuration."""
    use_lora: bool = True
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"]
    )
    num_epochs: int = 2
    learning_rate: float = 1e-4
    batch_size: int = 4
    gradient_accumulation_steps: int = 8


@dataclass
class InferenceConfig:
    """Inference / generation configuration."""
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.3
    do_sample: bool = True
    num_beams: int = 1
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None


# ── Convenience globals ───────────────────────────────────────────────────────
DATA_CFG    = DataConfig()
MODEL_CFG   = ModelConfig()
TRAIN_CFG   = TrainingConfig()
FINETUNE_CFG = FineTuningConfig()
INFER_CFG   = InferenceConfig()


def print_config():
    """Pretty-print model size and estimated parameter count."""
    cfg = MODEL_CFG
    # Rough estimate: embedding + attn + FFN (SwiGLU has 3 matrices)
    hidden = int(cfg.n_embd * 8 / 3)
    hidden = (hidden + 63) // 64 * 64
    attn = cfg.n_layer * cfg.n_embd * (cfg.n_embd + 2 * (cfg.n_kv_head * (cfg.n_embd // cfg.n_head)) + cfg.n_embd)
    ffn  = cfg.n_layer * (cfg.n_embd * hidden * 3)
    emb  = cfg.vocab_size * cfg.n_embd
    total = attn + ffn + emb
    print(f"\n{'='*60}")
    print(f"  Model size preset  : {MODEL_SIZE.upper()}")
    print(f"  n_embd / n_layer   : {cfg.n_embd} / {cfg.n_layer}")
    print(f"  n_head / n_kv_head : {cfg.n_head} / {cfg.n_kv_head}  (GQA)")
    print(f"  context length     : {cfg.n_positions}")
    print(f"  Estimated params   : ~{total/1e6:.0f}M")
    print(f"  Dataset source     : {DATA_CFG.default_source}")
    print(f"  BF16 / FlashAttn   : {TRAIN_CFG.bf16} / {TRAIN_CFG.use_flash_attention}")
    print(f"  Grad checkpoint    : {TRAIN_CFG.gradient_checkpointing}")
    print(f"  Seq packing        : {TRAIN_CFG.pack_sequences}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    print_config()
