"""
train.py — Full training loop for large-scale chatbot

Features:
  • BF16 / FP16 mixed precision
  • Gradient accumulation (effective batch control)
  • Cosine LR scheduler with warmup
  • Sequence packing for maximum GPU utilization
  • Gradient checkpointing (memory vs compute tradeoff)
  • torch.compile (optional, PyTorch 2.0+ speed boost)
  • Checkpoint save / resume
  • Early stopping
  • Multi-GPU via DataParallel (or use `torchrun` for DDP)
  • W&B logging (optional)
"""

import os
import sys
import json
import math
import time
import logging
import argparse
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_scheduler
from tqdm import tqdm

from config import DATA_CFG, MODEL_CFG, TRAIN_CFG, print_config
from data_prep import prepare_data, load_splits, get_tokenizer, ConversationDataset, PackedConversationDataset
from model import get_model, ChatbotGPT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/train.log"),
    ],
)
logger = logging.getLogger(__name__)
os.makedirs("logs", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
#  Mixed precision context
# ──────────────────────────────────────────────────────────────────────────────

def get_amp_ctx(device):
    """Return the right autocast context for the hardware."""
    if TRAIN_CFG.bf16 and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    elif TRAIN_CFG.fp16 and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    else:
        import contextlib
        return contextlib.nullcontext()


def perplexity(loss: float) -> float:
    return math.exp(min(loss, 20))


# ──────────────────────────────────────────────────────────────────────────────
#  Evaluation
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    amp_ctx = get_amp_ctx(device)

    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        with amp_ctx:
            raw = model.module if hasattr(model, "module") else model
            out = raw(input_ids, attention_mask=attention_mask, labels=labels)
            loss = out["loss"]

        n_tok = (labels != -100).sum().item()
        total_loss   += loss.item() * n_tok
        total_tokens += n_tok

    avg_loss = total_loss / max(total_tokens, 1)
    return avg_loss, perplexity(avg_loss)


# ──────────────────────────────────────────────────────────────────────────────
#  Checkpoint utilities
# ──────────────────────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, scheduler, scaler, epoch, step, val_loss, tag="best"):
    raw = model.module if hasattr(model, "module") else model
    path = Path(TRAIN_CFG.output_dir) / f"checkpoint_{tag}"
    path.mkdir(parents=True, exist_ok=True)

    torch.save(raw.state_dict(), path / "model.pt")
    torch.save({
        "epoch": epoch, "step": step, "val_loss": val_loss,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler":    scaler.state_dict() if scaler else None,
    }, path / "trainer_state.pt")
    logger.info(f"Checkpoint saved → {path}  (val_loss={val_loss:.4f})")


def load_checkpoint(model, optimizer, scheduler, scaler, tag="best"):
    path = Path(TRAIN_CFG.output_dir) / f"checkpoint_{tag}"
    state_path = path / "trainer_state.pt"
    model_path = path / "model.pt"

    if not state_path.exists():
        return 0, 0, float("inf")

    raw = model.module if hasattr(model, "module") else model
    if model_path.exists():
        raw.load_state_dict(torch.load(model_path, map_location="cpu"))

    state = torch.load(state_path, map_location="cpu")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])

    logger.info(f"Resumed from {path}  epoch={state['epoch']}  step={state['step']}")
    return state["epoch"], state["step"], state["val_loss"]


# ──────────────────────────────────────────────────────────────────────────────
#  Main training function
# ──────────────────────────────────────────────────────────────────────────────

def train(
    source: str = None,
    custom_path: Optional[str] = None,
    file_type: str = "csv",
    resume: bool = False,
    use_compile: bool = False,
):
    print_config()

    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count()
    logger.info(f"Device: {device}  |  GPUs: {n_gpus}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    torch.manual_seed(TRAIN_CFG.seed)

    # ── Data ──────────────────────────────────────────────────────────────
    src = source or DATA_CFG.default_source
    if not Path(DATA_CFG.train_file).exists():
        prepare_data(src, custom_path, file_type)

    train_data, val_data, _ = load_splits()
    tokenizer = get_tokenizer()

    if TRAIN_CFG.pack_sequences:
        logger.info("Using sequence-packed datasets (maximum GPU utilization)")
        train_ds = PackedConversationDataset(train_data, tokenizer)
        val_ds   = PackedConversationDataset(val_data,   tokenizer)
    else:
        train_ds = ConversationDataset(train_data, tokenizer)
        val_ds   = ConversationDataset(val_data,   tokenizer)

    # num_workers=0 on Windows; set 4 on Linux
    n_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_ds, batch_size=TRAIN_CFG.batch_size,
        shuffle=True,  num_workers=n_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,   batch_size=TRAIN_CFG.eval_batch_size,
        shuffle=False, num_workers=n_workers, pin_memory=True,
    )
    logger.info(f"Train batches: {len(train_loader):,}  Val batches: {len(val_loader):,}")

    # ── Model ─────────────────────────────────────────────────────────────
    model = get_model(tokenizer)
    if n_gpus > 1:
        logger.info(f"Using {n_gpus} GPUs with DataParallel")
        model = nn.DataParallel(model)
    model = model.to(device)

    if use_compile:
        try:
            logger.info("Compiling model with torch.compile (requires PyTorch 2.0+) ...")
            model = torch.compile(model)
            logger.info("torch.compile successful ✅")
        except Exception as e:
            logger.warning(f"torch.compile failed: {e}. Continuing without compilation.")

    # ── Optimizer ─────────────────────────────────────────────────────────
    no_decay = ["bias", "RMSNorm", "LayerNorm", "layer_norm", "ln_f"]
    param_groups = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": TRAIN_CFG.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": 0.0},
    ]
    optimizer = AdamW(param_groups, lr=TRAIN_CFG.learning_rate, fused=device.type == "cuda")

    total_steps  = len(train_loader) * TRAIN_CFG.num_epochs // TRAIN_CFG.gradient_accumulation_steps
    scheduler = get_scheduler(
        TRAIN_CFG.lr_scheduler_type, optimizer=optimizer,
        num_warmup_steps=TRAIN_CFG.warmup_steps,
        num_training_steps=total_steps,
    )

    # GradScaler only for FP16 (not needed for BF16 which has better dynamic range)
    scaler = torch.cuda.amp.GradScaler(enabled=TRAIN_CFG.fp16 and device.type == "cuda")
    amp_ctx = get_amp_ctx(device)

    # ── W&B ───────────────────────────────────────────────────────────────
    if TRAIN_CFG.use_wandb:
        try:
            import wandb
            wandb.init(project=TRAIN_CFG.wandb_project)
        except ImportError:
            logger.warning("wandb not installed; disabling.")
            TRAIN_CFG.use_wandb = False

    # ── Resume ────────────────────────────────────────────────────────────
    start_epoch, global_step, best_val_loss = 0, 0, float("inf")
    if resume:
        start_epoch, global_step, best_val_loss = load_checkpoint(
            model, optimizer, scheduler, scaler, tag="latest"
        )

    # ── Training loop ─────────────────────────────────────────────────────
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_ppl": []}

    logger.info(f"\n{'='*60}")
    logger.info(f"  Training for {TRAIN_CFG.num_epochs} epochs")
    logger.info(f"  Total optimizer steps : {total_steps:,}")
    logger.info(f"  Effective batch size  : {TRAIN_CFG.batch_size * TRAIN_CFG.gradient_accumulation_steps * max(n_gpus, 1)}")
    logger.info(f"{'='*60}\n")

    for epoch in range(start_epoch, TRAIN_CFG.num_epochs):
        model.train()
        epoch_loss, num_batches = 0.0, 0
        optimizer.zero_grad()
        t0 = time.time()

        pbar = tqdm(enumerate(train_loader), total=len(train_loader),
                    desc=f"Epoch {epoch+1}/{TRAIN_CFG.num_epochs}")

        for step, batch in pbar:
            input_ids      = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels         = batch["labels"].to(device, non_blocking=True)

            with amp_ctx:
                raw = model.module if hasattr(model, "module") else model
                if isinstance(raw, ChatbotGPT):
                    out  = model(input_ids, attention_mask=attention_mask, labels=labels)
                    loss = out["loss"]
                else:
                    out  = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = out.loss
                loss = loss / TRAIN_CFG.gradient_accumulation_steps

            scaler.scale(loss).backward()

            if (step + 1) % TRAIN_CFG.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                raw_loss = loss.item() * TRAIN_CFG.gradient_accumulation_steps
                epoch_loss  += raw_loss
                num_batches += 1

                if global_step % TRAIN_CFG.logging_steps == 0:
                    lr  = scheduler.get_last_lr()[0]
                    ppl = perplexity(epoch_loss / num_batches)
                    pbar.set_postfix(loss=f"{raw_loss:.4f}", ppl=f"{ppl:.1f}", lr=f"{lr:.2e}")
                    if TRAIN_CFG.use_wandb:
                        import wandb
                        wandb.log({"train/loss": raw_loss, "train/ppl": ppl, "lr": lr},
                                  step=global_step)

                if global_step % TRAIN_CFG.eval_steps == 0:
                    val_loss, val_ppl = evaluate(model, val_loader, device)
                    logger.info(f"[step {global_step}] val_loss={val_loss:.4f}  val_ppl={val_ppl:.1f}")
                    model.train()

                    save_checkpoint(model, optimizer, scheduler, scaler,
                                    epoch, global_step, val_loss, tag="latest")
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint(model, optimizer, scheduler, scaler,
                                        epoch, global_step, val_loss, tag="best")
                        patience_counter = 0
                        logger.info(f"  ✅ New best val_loss={best_val_loss:.4f}")
                    else:
                        patience_counter += 1
                        logger.info(f"  Patience: {patience_counter}/{TRAIN_CFG.early_stopping_patience}")
                        if patience_counter >= TRAIN_CFG.early_stopping_patience:
                            logger.info("Early stopping triggered.")
                            break

        val_loss, val_ppl      = evaluate(model, val_loader, device)
        avg_train_loss         = epoch_loss / max(num_batches, 1)
        elapsed                = time.time() - t0

        logger.info(
            f"Epoch {epoch+1} | train={avg_train_loss:.4f} | "
            f"val={val_loss:.4f} | ppl={val_ppl:.1f} | {elapsed:.0f}s"
        )
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["val_ppl"].append(val_ppl)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, scheduler, scaler,
                            epoch, global_step, val_loss, tag="best")

        save_checkpoint(model, optimizer, scheduler, scaler,
                        epoch, global_step, val_loss, tag="latest")

        if patience_counter >= TRAIN_CFG.early_stopping_patience:
            break

    with open("logs/training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"✅ Training complete. Best val_loss={best_val_loss:.4f}")
    return history


# ──────────────────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train large chatbot from scratch")
    parser.add_argument("--source", default=None,
        choices=["combined", "oasst1", "blended", "redpajama", "daily_dialog", "custom"])
    parser.add_argument("--custom_path", default=None)
    parser.add_argument("--file_type",   default="csv", choices=["csv", "json"])
    parser.add_argument("--resume",      action="store_true")
    parser.add_argument("--compile",     action="store_true",
                        help="Enable torch.compile (PyTorch 2.0+, Linux only)")
    args = parser.parse_args()

    train(
        source=args.source,
        custom_path=args.custom_path,
        file_type=args.file_type,
        resume=args.resume,
        use_compile=args.compile,
    )
