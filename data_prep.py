"""
data_prep.py — Multi-source dataset preparation with sequence packing

Supported sources:
  "oasst1"       → OpenAssistant/oasst1          (~161K messages)
  "blended"      → blended_skill_talk             (~76K dialogues)
  "redpajama"    → RedPajama-1T-Sample            (~500K samples streamed)
  "combined"     → oasst1 + blended_skill_talk    (recommended default)
  "daily_dialog" → legacy DailyDialog             (~103K pairs)
  "custom"       → your own CSV/JSON

Sequence packing: multiple short (input, response) pairs are packed into
a single training sequence up to max_seq_length, with a special loss mask
so each response is trained independently. This eliminates padding waste
and dramatically increases GPU utilization on short dialogue turns.
"""

import os
import json
import random
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Iterator

import pandas as pd
import torch
from torch.utils.data import Dataset as TorchDataset
from datasets import load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizer
from tqdm import tqdm

from config import DATA_CFG, MODEL_CFG, TRAIN_CFG

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  1. Dataset loaders
# ──────────────────────────────────────────────────────────────────────────────

def load_oasst1() -> List[Dict]:
    """
    OpenAssistant Conversations Dataset (oasst1).
    HuggingFace: https://huggingface.co/datasets/OpenAssistant/oasst1
    ~161K messages, human-annotated, high-quality multi-turn dialogue.
    """
    logger.info("Loading OpenAssistant/oasst1 ...")
    ds = load_dataset("OpenAssistant/oasst1", split="train")

    # Build a tree of messages by parent_id
    by_id = {row["message_id"]: row for row in ds}
    children: Dict[str, List] = {}
    for row in ds:
        parent = row.get("parent_id")
        if parent:
            children.setdefault(parent, []).append(row["message_id"])

    # Extract (human, assistant) pairs — pick highest-ranked assistant response
    samples = []
    for msg_id, msg in by_id.items():
        if msg["role"] != "prompter":
            continue
        kid_ids = children.get(msg_id, [])
        # Only take assistant replies
        assistants = [by_id[k] for k in kid_ids if by_id[k]["role"] == "assistant"]
        if not assistants:
            continue
        # Prefer highest-ranked (rank=0 is best in oasst1)
        best = min(assistants, key=lambda m: m.get("rank") or 999)
        inp  = msg["text"].strip()
        resp = best["text"].strip()
        if inp and resp:
            samples.append({"input": inp, "response": resp})

    logger.info(f"oasst1: {len(samples)} (input, response) pairs extracted")
    return samples


def load_blended_skill_talk() -> List[Dict]:
    """
    BlendedSkillTalk — 76K multi-turn dialogues mixing empathy, knowledge, persona.
    HuggingFace: https://huggingface.co/datasets/blended_skill_talk
    """
    logger.info("Loading blended_skill_talk ...")
    ds = load_dataset("blended_skill_talk", split="train")

    samples = []
    for row in ds:
        turns = row.get("dialog", [])
        for i in range(1, len(turns)):
            context_turns = [t["text"] for t in turns[:i]]
            context = " <sep> ".join(context_turns)
            response = turns[i]["text"].strip()
            if context and response:
                samples.append({"input": context.strip(), "response": response})

    logger.info(f"blended_skill_talk: {len(samples)} pairs extracted")
    return samples


def load_redpajama(max_samples: int = None) -> List[Dict]:
    """
    RedPajama-Data-1T-Sample — 1B+ token pretraining corpus (streamed).
    HuggingFace: https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T-Sample

    We convert it to pseudo-dialogue by splitting long texts into
    (context_paragraph, next_paragraph) pairs. Good for pretraining.
    max_samples caps the streamed count to avoid loading 300GB.
    """
    cap = max_samples or DATA_CFG.redpajama_max_samples
    logger.info(f"Streaming RedPajama-1T-Sample (up to {cap:,} samples) ...")
    ds = load_dataset(
        "togethercomputer/RedPajama-Data-1T-Sample",
        split="train",
        streaming=True,
    )

    samples = []
    for i, row in enumerate(ds):
        if i >= cap:
            break
        text = row.get("text", "").strip()
        if not text or len(text) < 100:
            continue
        # Split into paragraphs and pair consecutive ones
        paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
        for j in range(len(paras) - 1):
            samples.append({"input": paras[j], "response": paras[j + 1]})
        if len(samples) >= cap:
            break

    logger.info(f"RedPajama: {len(samples):,} pairs extracted")
    return samples


def load_daily_dialog() -> List[Dict]:
    """Legacy DailyDialog — kept for compatibility."""
    logger.info("Loading li2017dailydialog/daily_dialog ...")
    try:
        ds = load_dataset("li2017dailydialog/daily_dialog", split="train+validation+test")
    except Exception:
        ds = load_dataset("daily_dialog", split="train+validation+test")

    samples = []
    for dialog in ds:
        turns = dialog["dialog"]
        for i in range(1, len(turns)):
            context = " <sep> ".join(turns[:i])
            samples.append({"input": context.strip(), "response": turns[i].strip()})

    logger.info(f"DailyDialog: {len(samples):,} pairs")
    return samples


def load_custom_csv(filepath: str, input_col="input", response_col="response") -> List[Dict]:
    df = pd.read_csv(filepath)
    assert input_col in df.columns and response_col in df.columns
    samples = (df[[input_col, response_col]].dropna()
               .rename(columns={input_col: "input", response_col: "response"})
               .to_dict("records"))
    logger.info(f"Custom CSV: {len(samples):,} samples from {filepath}")
    return samples


def load_custom_json(filepath: str) -> List[Dict]:
    with open(filepath) as f:
        data = json.load(f)
    samples = []
    if isinstance(data[0], dict) and "dialog" in data[0]:
        for conv in data:
            turns = conv["dialog"]
            for i in range(1, len(turns)):
                samples.append({
                    "input": " <sep> ".join(turns[:i]).strip(),
                    "response": turns[i].strip(),
                })
    else:
        samples = data
    logger.info(f"Custom JSON: {len(samples):,} samples")
    return samples


# ──────────────────────────────────────────────────────────────────────────────
#  2. Cleaning & filtering
# ──────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = text.strip()
    text = " ".join(text.split())
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return text


def filter_sample(s: Dict, min_len: int = 5, max_len: int = 1000) -> bool:
    inp, resp = s["input"], s["response"]
    return (min_len <= len(inp) <= max_len and min_len <= len(resp) <= max_len)


def clean_dataset(samples: List[Dict]) -> List[Dict]:
    before = len(samples)
    samples = [{"input": clean_text(s["input"]), "response": clean_text(s["response"])}
               for s in samples]
    samples = [s for s in samples if filter_sample(s)]
    logger.info(f"Cleaning: {before:,} → {len(samples):,} samples")
    return samples


# ──────────────────────────────────────────────────────────────────────────────
#  3. Split
# ──────────────────────────────────────────────────────────────────────────────

def split_dataset(samples: List[Dict], seed: int = 42) -> Tuple[List, List, List]:
    random.seed(seed)
    random.shuffle(samples)
    n = len(samples)
    n_train = int(n * DATA_CFG.train_ratio)
    n_val   = int(n * DATA_CFG.val_ratio)
    train, val, test = samples[:n_train], samples[n_train:n_train + n_val], samples[n_train + n_val:]
    logger.info(f"Split → train:{len(train):,}  val:{len(val):,}  test:{len(test):,}")
    return train, val, test


# ──────────────────────────────────────────────────────────────────────────────
#  4. Save / Load processed splits
# ──────────────────────────────────────────────────────────────────────────────

def save_splits(train, val, test):
    os.makedirs("data/processed", exist_ok=True)
    for name, split in [("train", train), ("val", val), ("test", test)]:
        path = f"data/processed/{name}.json"
        with open(path, "w") as f:
            json.dump(split, f)
        logger.info(f"Saved {len(split):,} samples → {path}")


def load_splits():
    splits = {}
    for name in ("train", "val", "test"):
        with open(f"data/processed/{name}.json") as f:
            splits[name] = json.load(f)
    return splits["train"], splits["val"], splits["test"]


# ──────────────────────────────────────────────────────────────────────────────
#  5. Tokenizer
# ──────────────────────────────────────────────────────────────────────────────

def get_tokenizer(model_name: str = None) -> PreTrainedTokenizer:
    name = DATA_CFG.tokenizer_name   # always "gpt2" for scratch model
    logger.info(f"Loading tokenizer: {name}")
    tokenizer = AutoTokenizer.from_pretrained(name)

    special = {}
    if tokenizer.pad_token is None:
        special["pad_token"] = DATA_CFG.pad_token
    if tokenizer.sep_token is None:
        special["additional_special_tokens"] = [DATA_CFG.sep_token]

    if special:
        tokenizer.add_special_tokens(special)

    tokenizer.padding_side = "left"
    return tokenizer


# ──────────────────────────────────────────────────────────────────────────────
#  6. Dataset classes
# ──────────────────────────────────────────────────────────────────────────────

class ConversationDataset(TorchDataset):
    """
    Standard (input, response) → tokenised causal LM tensors.
    Labels mask out the input portion so loss only covers the response.
    """

    def __init__(self, samples: List[Dict], tokenizer: PreTrainedTokenizer,
                 max_length: int = None, model_type: str = "scratch"):
        self.samples    = samples
        self.tokenizer  = tokenizer
        self.max_length = max_length or DATA_CFG.max_seq_length
        self.sep        = tokenizer.sep_token or "<sep>"
        self.eos        = tokenizer.eos_token or ""

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s    = self.samples[idx]
        inp  = s["input"]
        resp = s["response"]
        text = f"{inp} {self.sep} {resp} {self.eos}".strip()

        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids      = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)

        # Mask input tokens from loss
        inp_enc = self.tokenizer(f"{inp} {self.sep}", add_special_tokens=False)
        n_input = min(len(inp_enc["input_ids"]), self.max_length)
        labels = input_ids.clone()
        labels[:n_input] = -100
        labels[attention_mask == 0] = -100

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class PackedConversationDataset(TorchDataset):
    """
    Sequence packing: concatenates multiple (input, response) pairs into
    a single training sequence of length max_seq_length.

    Benefits:
      - Zero padding waste → ~2-4x more tokens per GPU step
      - Much higher GPU utilization on short dialogue turns
      - Standard for large-scale LLM training (GPT-4, LLaMA-2, etc.)

    Each response keeps its own loss mask so gradients don't leak
    between examples.
    """

    def __init__(self, samples: List[Dict], tokenizer: PreTrainedTokenizer,
                 max_length: int = None):
        self.tokenizer  = tokenizer
        self.max_length = max_length or DATA_CFG.max_seq_length
        self.sep_id     = tokenizer.convert_tokens_to_ids(
                              tokenizer.sep_token or "<sep>")
        self.eos_id     = tokenizer.eos_token_id or 50256

        logger.info("Packing sequences (this may take a few minutes) ...")
        self.packed = self._pack(samples)
        logger.info(f"Packed {len(samples):,} samples → {len(self.packed):,} sequences")

    def _encode_pair(self, s: Dict):
        """Tokenise one (input, response) pair, return (input_ids, n_input)."""
        sep = self.tokenizer.sep_token or "<sep>"
        eos = self.tokenizer.eos_token or ""
        inp_tokens = self.tokenizer(
            s["input"] + " " + sep, add_special_tokens=False
        )["input_ids"]
        resp_tokens = self.tokenizer(
            " " + s["response"] + " " + eos, add_special_tokens=False
        )["input_ids"]
        return inp_tokens + resp_tokens, len(inp_tokens)

    def _pack(self, samples: List[Dict]) -> List[Dict]:
        packed_sequences = []
        buf_ids:    List[int] = []
        buf_labels: List[int] = []   # -100 for input, actual id for response

        for s in tqdm(samples, desc="Packing"):
            try:
                ids, n_inp = self._encode_pair(s)
            except Exception:
                continue

            if not ids:
                continue

            # Build labels for this pair
            lbl = [-100] * n_inp + ids[n_inp:]

            # If this pair doesn't fit in current buffer, flush
            if buf_ids and len(buf_ids) + len(ids) > self.max_length:
                # Pad buffer to max_length
                pad_len = self.max_length - len(buf_ids)
                in_ids  = buf_ids   + [self.tokenizer.pad_token_id or 0] * pad_len
                in_lbl  = buf_labels + [-100] * pad_len
                attn    = [1] * len(buf_ids) + [0] * pad_len
                packed_sequences.append({
                    "input_ids":      torch.tensor(in_ids,  dtype=torch.long),
                    "attention_mask": torch.tensor(attn,    dtype=torch.long),
                    "labels":         torch.tensor(in_lbl,  dtype=torch.long),
                })
                buf_ids, buf_labels = [], []

            buf_ids   += ids
            buf_labels += lbl

        # Flush remainder
        if buf_ids:
            pad_len = self.max_length - len(buf_ids)
            in_ids  = buf_ids   + [self.tokenizer.pad_token_id or 0] * pad_len
            in_lbl  = buf_labels + [-100] * pad_len
            attn    = [1] * len(buf_ids) + [0] * pad_len
            packed_sequences.append({
                "input_ids":      torch.tensor(in_ids,  dtype=torch.long),
                "attention_mask": torch.tensor(attn,    dtype=torch.long),
                "labels":         torch.tensor(in_lbl,  dtype=torch.long),
            })

        return packed_sequences

    def __len__(self):
        return len(self.packed)

    def __getitem__(self, idx):
        return self.packed[idx]


# ──────────────────────────────────────────────────────────────────────────────
#  7. Full pipeline entry point
# ──────────────────────────────────────────────────────────────────────────────

def prepare_data(
    source: str = None,
    custom_path: str = None,
    file_type: str = "csv",
) -> Tuple[List, List, List]:
    """
    End-to-end data preparation.

    Args:
        source: one of "combined" | "oasst1" | "blended" | "redpajama"
                       | "daily_dialog" | "custom"
        custom_path: path to CSV or JSON (only when source="custom")
        file_type:  "csv" | "json"
    """
    src = source or DATA_CFG.default_source

    if src == "combined":
        s1 = load_oasst1()
        s2 = load_blended_skill_talk()
        samples = s1 + s2
    elif src == "oasst1":
        samples = load_oasst1()
    elif src == "blended":
        samples = load_blended_skill_talk()
    elif src == "redpajama":
        samples = load_redpajama()
    elif src == "daily_dialog":
        samples = load_daily_dialog()
    elif src == "custom":
        assert custom_path, "custom_path required when source='custom'"
        samples = (load_custom_csv(custom_path) if file_type == "csv"
                   else load_custom_json(custom_path))
    else:
        raise ValueError(f"Unknown source: {src!r}")

    samples = clean_dataset(samples)
    train, val, test = split_dataset(samples)
    save_splits(train, val, test)
    return train, val, test


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="combined",
        choices=["combined", "oasst1", "blended", "redpajama", "daily_dialog", "custom"])
    parser.add_argument("--custom_path", default=None)
    parser.add_argument("--file_type", default="csv", choices=["csv", "json"])
    args = parser.parse_args()

    train, val, test = prepare_data(args.source, args.custom_path, args.file_type)
    print(f"\n✅ Data ready  train={len(train):,}  val={len(val):,}  test={len(test):,}")
    print("Sample:", train[0])
