#!/usr/bin/env python3
"""
run_pipeline.py — One-command pipeline runner (large-scale edition)

Dataset options (--source):
  combined     → oasst1 + BlendedSkillTalk (default, best for chat)
  oasst1       → OpenAssistant only
  blended      → BlendedSkillTalk only
  redpajama    → RedPajama-1T-Sample (massive pretraining scale)
  daily_dialog → legacy DailyDialog (small, for quick tests)
  custom       → your own CSV/JSON

Model size (set via env var before running):
  MODEL_SIZE=small   python run_pipeline.py --mode train_scratch   # ~117M
  MODEL_SIZE=medium  python run_pipeline.py --mode train_scratch   # ~350M (default)
  MODEL_SIZE=large   python run_pipeline.py --mode train_scratch   # ~770M
  MODEL_SIZE=xl      python run_pipeline.py --mode train_scratch   # ~1.3B

Examples:
  python run_pipeline.py --mode train_scratch
  python run_pipeline.py --mode train_scratch --source oasst1 --compile
  python run_pipeline.py --mode data --source redpajama
  python run_pipeline.py --mode eval --checkpoint checkpoints/checkpoint_best
  python run_pipeline.py --mode chat --checkpoint checkpoints/checkpoint_best --ui
  python run_pipeline.py --mode full
"""

import sys
import argparse
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SOURCE_CHOICES = ["combined", "oasst1", "blended", "redpajama", "daily_dialog", "custom"]


def run_data_prep(args):
    from data_prep import prepare_data
    logger.info("=== STEP 1: Data Preparation ===")
    train, val, test = prepare_data(
        source=args.source,
        custom_path=args.custom_path,
        file_type=args.file_type,
    )
    logger.info(f"Data ready: train={len(train):,}  val={len(val):,}  test={len(test):,}")
    return train, val, test


def run_train(args):
    from train import train
    logger.info("=== STEP 2: Training from scratch ===")
    history = train(
        source=args.source,
        custom_path=args.custom_path,
        file_type=args.file_type,
        resume=args.resume,
        use_compile=getattr(args, "compile", False),
    )
    return history


def run_finetune(args):
    from finetune import finetune
    logger.info("=== STEP 2: Fine-tuning with LoRA ===")
    finetune(
        model_name=args.model,
        source=args.source,
        custom_path=args.custom_path,
        file_type=args.file_type,
        use_lora=not args.full_finetune,
        output_dir=args.output_dir or "models/finetuned",
    )


def run_eval(args):
    from evaluate import run_evaluation
    checkpoint = args.checkpoint or "checkpoints/checkpoint_best"
    logger.info(f"=== STEP 3: Evaluation — {checkpoint} ===")
    results = run_evaluation(
        checkpoint_path=checkpoint,
        use_lora=args.lora,
        max_gen_samples=args.max_eval_samples,
    )
    return results


def run_chat(args):
    from chat import load_for_inference, cli_chat, gradio_ui
    checkpoint = args.checkpoint or "checkpoints/checkpoint_best"
    logger.info(f"=== Loading model for chat: {checkpoint} ===")
    model, tokenizer, device = load_for_inference(checkpoint, use_lora=args.lora)
    if args.ui:
        gradio_ui(model, tokenizer, device)
    else:
        cli_chat(model, tokenizer, device)


def run_plot(args):
    from plot_results import load_history, load_eval, plot_training, plot_eval_metrics
    logger.info("=== Plotting results ===")
    history = load_history()
    if history:
        plot_training(history)
    metrics = load_eval()
    if metrics:
        plot_eval_metrics(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Large-scale chatbot pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--mode", required=True,
        choices=["data", "train_scratch", "finetune", "eval", "chat", "plot", "full"])

    # Data
    parser.add_argument("--source", default="combined", choices=SOURCE_CHOICES)
    parser.add_argument("--custom_path", default=None)
    parser.add_argument("--file_type", default="csv", choices=["csv", "json"])

    # Model
    parser.add_argument("--model", default="microsoft/DialoGPT-medium")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--full_finetune", action="store_true")

    # Training
    parser.add_argument("--resume",  action="store_true")
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile for extra speed (PyTorch 2.0+, Linux)")

    # Eval
    parser.add_argument("--max_eval_samples", type=int, default=500)

    # Chat
    parser.add_argument("--ui", action="store_true")

    args = parser.parse_args()

    if args.mode == "data":
        run_data_prep(args)

    elif args.mode == "train_scratch":
        run_data_prep(args)
        run_train(args)
        run_plot(args)

    elif args.mode == "finetune":
        run_data_prep(args)
        run_finetune(args)

    elif args.mode == "eval":
        run_eval(args)

    elif args.mode == "chat":
        run_chat(args)

    elif args.mode == "plot":
        run_plot(args)

    elif args.mode == "full":
        logger.info("Running FULL pipeline: data → train → eval → plot")
        run_data_prep(args)
        run_train(args)
        run_eval(args)
        run_plot(args)

    logger.info("Done ✅")
