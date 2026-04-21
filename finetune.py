"""
finetune.py — LoRA / Full fine-tuning on a pre-trained model
Using HuggingFace PEFT + TRL (SFTTrainer)

Usage:
  python finetune.py --model microsoft/DialoGPT-medium --source daily_dialog
  python finetune.py --model microsoft/DialoGPT-medium --source custom --custom_path data/mychats.csv
  python finetune.py --full_finetune   # disable LoRA
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset
from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
    prepare_model_for_kbit_training,
    PeftModel,
)

from config import MODEL_CFG, FINETUNE_CFG, DATA_CFG
from data_prep import prepare_data, load_splits, get_tokenizer, ConversationDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  LoRA Setup
# ─────────────────────────────────────────────

def apply_lora(model, tokenizer):
    """Wrap a model with LoRA adapters."""
    # Detect target modules automatically if not set
    target_modules = FINETUNE_CFG.lora_target_modules
    if not target_modules:
        # Auto-detect for GPT-2 style
        target_modules = ["c_attn", "c_proj"]

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=FINETUNE_CFG.lora_r,
        lora_alpha=FINETUNE_CFG.lora_alpha,
        lora_dropout=FINETUNE_CFG.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


# ─────────────────────────────────────────────
#  Dataset formatting for SFT
# ─────────────────────────────────────────────

def format_as_hf_dataset(samples, tokenizer, max_length: int = 768):
    """Convert list of dicts to a HuggingFace Dataset with tokenised fields."""
    sep = tokenizer.sep_token or "<sep>"
    eos = tokenizer.eos_token or ""

    texts = [
        f"{s['input']} {sep} {s['response']} {eos}".strip()
        for s in samples
    ]

    def tokenize(batch):
        enc = tokenizer(
            batch["text"],
            max_length=max_length,
            truncation=True,
            padding="max_length",
        )
        enc["labels"] = enc["input_ids"].copy()
        return enc

    ds = Dataset.from_dict({"text": texts})
    ds = ds.map(tokenize, batched=True, remove_columns=["text"])
    ds.set_format("torch")
    return ds


# ─────────────────────────────────────────────
#  Main fine-tuning entry point
# ─────────────────────────────────────────────

def finetune(
    model_name: str = None,
    source: str = "daily_dialog",
    custom_path: Optional[str] = None,
    file_type: str = "csv",
    use_lora: bool = True,
    output_dir: str = "models/finetuned",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}  |  GPUs: {torch.cuda.device_count()}")

    model_id = model_name or MODEL_CFG.base_model
    logger.info(f"Fine-tuning: {model_id}  |  LoRA: {use_lora}")

    # ── Data ─────────────────────────────────────
    if not Path(DATA_CFG.train_file).exists():
        prepare_data(source, custom_path, file_type)

    train_data, val_data, _ = load_splits()

    # ── Tokenizer ────────────────────────────────
    tokenizer = get_tokenizer(model_id)

    # ── Model ────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False   # disable KV cache during training

    if use_lora:
        model = apply_lora(model, tokenizer)
    else:
        logger.info("Full fine-tuning (no LoRA)")

    # ── Datasets ────────────────────────────────
    train_ds = format_as_hf_dataset(train_data, tokenizer)
    val_ds   = format_as_hf_dataset(val_data, tokenizer)

    logger.info(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    # ── Training args ───────────────────────────
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=FINETUNE_CFG.num_epochs,
        per_device_train_batch_size=FINETUNE_CFG.batch_size,
        per_device_eval_batch_size=FINETUNE_CFG.batch_size * 2,
        gradient_accumulation_steps=FINETUNE_CFG.gradient_accumulation_steps,
        learning_rate=FINETUNE_CFG.learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        fp16=torch.cuda.is_available(),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",        # change to "wandb" if desired
        dataloader_num_workers=4,
        remove_unused_columns=False,
    )

    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    # ── Train ────────────────────────────────────
    logger.info("Starting fine-tuning...")
    trainer.train()

    # ── Save ─────────────────────────────────────
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if use_lora:
        model.save_pretrained(output_dir)
        logger.info(f"LoRA adapters saved → {output_dir}")
    else:
        trainer.save_model(output_dir)

    tokenizer.save_pretrained(output_dir)
    logger.info(f"✅ Fine-tuning complete. Model saved → {output_dir}")


# ─────────────────────────────────────────────
#  Merge LoRA weights back into base model
# ─────────────────────────────────────────────

def merge_lora(base_model_id: str, lora_dir: str, output_dir: str = "models/merged"):
    """Merge LoRA weights into the base model for deployment."""
    logger.info(f"Merging LoRA from {lora_dir} into {base_model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(lora_dir)
    base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, lora_dir)
    merged = model.merge_and_unload()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Merged model saved → {output_dir}")


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune chatbot with LoRA")
    parser.add_argument("--model",       default=None, help="HuggingFace model ID")
    parser.add_argument("--source",      default="daily_dialog",
                        choices=["daily_dialog", "custom"])
    parser.add_argument("--custom_path", default=None)
    parser.add_argument("--file_type",   default="csv")
    parser.add_argument("--output_dir",  default="models/finetuned")
    parser.add_argument("--full_finetune", action="store_true",
                        help="Disable LoRA — fine-tune all weights")
    parser.add_argument("--merge_lora",  action="store_true",
                        help="Merge LoRA adapters after training")
    args = parser.parse_args()

    finetune(
        model_name=args.model,
        source=args.source,
        custom_path=args.custom_path,
        file_type=args.file_type,
        use_lora=not args.full_finetune,
        output_dir=args.output_dir,
    )

    if args.merge_lora:
        merge_lora(
            base_model_id=args.model or MODEL_CFG.base_model,
            lora_dir=args.output_dir,
            output_dir=args.output_dir + "_merged",
        )
