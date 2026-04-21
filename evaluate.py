"""
evaluate.py — Comprehensive evaluation on the test set

Metrics:
  • Perplexity
  • BLEU-1/2/4
  • ROUGE-L
  • Distinct-1 / Distinct-2  (response diversity)
  • Average response length

Usage:
  python evaluate.py --checkpoint checkpoints/checkpoint_best
  python evaluate.py --checkpoint models/finetuned --lora
"""

import os
import sys
import json
import math
import logging
import argparse
from collections import Counter
from pathlib import Path
from typing import List, Dict, Tuple

import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer

from config import MODEL_CFG, INFER_CFG, DATA_CFG
from data_prep import load_splits, get_tokenizer, ConversationDataset
from model import get_model, ChatbotGPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)


# ─────────────────────────────────────────────
#  Load model helper
# ─────────────────────────────────────────────

def load_model_for_eval(checkpoint_path: str, use_lora: bool = False, device=None):
    """Load a trained model from checkpoint."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Try HuggingFace format first
    config_path = Path(checkpoint_path) / "config.json"
    if config_path.exists():
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        if use_lora:
            from peft import PeftModel
            base_name = MODEL_CFG.base_model
            base = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.float16)
            base.resize_token_embeddings(len(tokenizer))
            model = PeftModel.from_pretrained(base, checkpoint_path)
        else:
            model = AutoModelForCausalLM.from_pretrained(checkpoint_path, torch_dtype=torch.float16)
    else:
        # Custom ChatbotGPT format
        tokenizer = get_tokenizer()
        model = get_model(tokenizer, "scratch")
        state_dict = torch.load(Path(checkpoint_path) / "model.pt", map_location="cpu")
        model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()
    return model, tokenizer


# ─────────────────────────────────────────────
#  Perplexity
# ─────────────────────────────────────────────

@torch.no_grad()
def compute_perplexity(model, dataloader, device, use_amp: bool = True) -> float:
    total_loss, total_tokens = 0.0, 0
    for batch in tqdm(dataloader, desc="Perplexity"):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        with autocast(enabled=use_amp and device.type == "cuda"):
            if isinstance(model, ChatbotGPT):
                out  = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = out["loss"]
            else:
                out  = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss

        n = (labels != -100).sum().item()
        total_loss   += loss.item() * n
        total_tokens += n

    avg_loss = total_loss / max(total_tokens, 1)
    return math.exp(min(avg_loss, 20))


# ─────────────────────────────────────────────
#  Response Generation
# ─────────────────────────────────────────────

@torch.no_grad()
def generate_responses(model, tokenizer, samples: List[Dict],
                        device, max_samples: int = 500) -> Tuple[List[str], List[str]]:
    """Generate model responses for a list of samples."""
    model.eval()
    hypotheses, references = [], []
    sep    = tokenizer.sep_token or "<sep>"
    eos_id = tokenizer.eos_token_id

    for sample in tqdm(samples[:max_samples], desc="Generating"):
        inp = sample["input"]
        ref = sample["response"]

        prompt = f"{inp} {sep}"
        enc    = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=DATA_CFG.max_input_length)
        input_ids = enc["input_ids"].to(device)

        if isinstance(model, ChatbotGPT):
            out_ids = model.generate(
                input_ids,
                max_new_tokens=INFER_CFG.max_new_tokens,
                temperature=INFER_CFG.temperature,
                top_p=INFER_CFG.top_p,
                top_k=INFER_CFG.top_k,
                repetition_penalty=INFER_CFG.repetition_penalty,
                eos_token_id=eos_id,
            )
        else:
            out_ids = model.generate(
                input_ids,
                max_new_tokens=INFER_CFG.max_new_tokens,
                do_sample=True,
                temperature=INFER_CFG.temperature,
                top_p=INFER_CFG.top_p,
                top_k=INFER_CFG.top_k,
                repetition_penalty=INFER_CFG.repetition_penalty,
                eos_token_id=eos_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only the newly generated tokens
        new_tokens = out_ids[0][input_ids.shape[1]:]
        response   = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        hypotheses.append(response)
        references.append(ref)

    return hypotheses, references


# ─────────────────────────────────────────────
#  BLEU
# ─────────────────────────────────────────────

def compute_bleu(hypotheses: List[str], references: List[str]) -> Dict[str, float]:
    hyp_tok = [nltk.word_tokenize(h.lower()) for h in hypotheses]
    ref_tok = [[nltk.word_tokenize(r.lower())] for r in references]
    smooth  = SmoothingFunction().method1
    return {
        "bleu-1": corpus_bleu(ref_tok, hyp_tok, weights=(1,0,0,0), smoothing_function=smooth),
        "bleu-2": corpus_bleu(ref_tok, hyp_tok, weights=(.5,.5,0,0), smoothing_function=smooth),
        "bleu-4": corpus_bleu(ref_tok, hyp_tok, weights=(.25,.25,.25,.25), smoothing_function=smooth),
    }


# ─────────────────────────────────────────────
#  ROUGE
# ─────────────────────────────────────────────

def compute_rouge(hypotheses: List[str], references: List[str]) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [scorer.score(r, h)["rougeL"].fmeasure
              for h, r in zip(hypotheses, references)]
    return {"rouge-L": float(np.mean(scores))}


# ─────────────────────────────────────────────
#  Distinct-N (diversity)
# ─────────────────────────────────────────────

def compute_distinct(hypotheses: List[str], n: int = 1) -> float:
    all_ngrams, unique_ngrams = [], set()
    for h in hypotheses:
        tokens = nltk.word_tokenize(h.lower())
        ngrams = list(zip(*[tokens[i:] for i in range(n)]))
        all_ngrams.extend(ngrams)
        unique_ngrams.update(ngrams)
    if not all_ngrams:
        return 0.0
    return len(unique_ngrams) / len(all_ngrams)


# ─────────────────────────────────────────────
#  Full evaluation runner
# ─────────────────────────────────────────────

def run_evaluation(checkpoint_path: str, use_lora: bool = False,
                   max_gen_samples: int = 500) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Evaluating: {checkpoint_path}  device: {device}")

    model, tokenizer = load_model_for_eval(checkpoint_path, use_lora, device)

    _, _, test_data = load_splits()
    model_type = "scratch" if isinstance(model, ChatbotGPT) else MODEL_CFG.model_type

    test_ds = ConversationDataset(test_data, tokenizer, model_type=model_type)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2)

    results = {}

    # 1. Perplexity
    logger.info("Computing perplexity...")
    ppl = compute_perplexity(model, test_loader, device)
    results["perplexity"] = round(ppl, 2)
    logger.info(f"  Perplexity: {ppl:.2f}")

    # 2. Generate responses
    logger.info(f"Generating responses (max {max_gen_samples} samples)...")
    hyps, refs = generate_responses(model, tokenizer, test_data, device, max_gen_samples)

    # 3. BLEU
    bleu = compute_bleu(hyps, refs)
    results.update({k: round(v, 4) for k, v in bleu.items()})
    logger.info(f"  BLEU: {bleu}")

    # 4. ROUGE
    rouge = compute_rouge(hyps, refs)
    results.update({k: round(v, 4) for k, v in rouge.items()})
    logger.info(f"  ROUGE: {rouge}")

    # 5. Distinct
    d1 = compute_distinct(hyps, n=1)
    d2 = compute_distinct(hyps, n=2)
    results["distinct-1"] = round(d1, 4)
    results["distinct-2"] = round(d2, 4)
    logger.info(f"  Distinct-1: {d1:.4f}  Distinct-2: {d2:.4f}")

    # 6. Avg response length
    avg_len = np.mean([len(h.split()) for h in hyps])
    results["avg_response_len"] = round(float(avg_len), 2)
    logger.info(f"  Avg response length: {avg_len:.1f} words")

    # Save results
    out_path = "logs/eval_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved → {out_path}")

    # Pretty print
    print("\n" + "="*50)
    print("  EVALUATION RESULTS")
    print("="*50)
    for k, v in results.items():
        print(f"  {k:<22} {v}")
    print("="*50)

    # Save sample responses
    samples_out = [
        {"input": test_data[i]["input"], "reference": refs[i], "generated": hyps[i]}
        for i in range(min(50, len(hyps)))
    ]
    with open("logs/sample_responses.json", "w") as f:
        json.dump(samples_out, f, indent=2)
    logger.info("Sample responses saved → logs/sample_responses.json")

    return results


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate chatbot model")
    parser.add_argument("--checkpoint",  required=True,
                        help="Path to checkpoint directory")
    parser.add_argument("--lora",        action="store_true",
                        help="Load LoRA adapter weights")
    parser.add_argument("--max_samples", type=int, default=500,
                        help="Max test samples for generation metrics")
    args = parser.parse_args()

    run_evaluation(args.checkpoint, use_lora=args.lora,
                   max_gen_samples=args.max_samples)
