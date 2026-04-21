"""
chat.py — Interactive chatbot inference

Two modes:
  1. CLI chat loop (terminal)
  2. Gradio web UI (--ui flag)

Usage:
  python chat.py --checkpoint checkpoints/checkpoint_best
  python chat.py --checkpoint models/finetuned --lora --ui
"""

import sys
import logging
import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import MODEL_CFG, INFER_CFG, DATA_CFG
from model import ChatbotGPT, get_model
from data_prep import get_tokenizer

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  Model loading
# ─────────────────────────────────────────────

def load_for_inference(checkpoint_path: str, use_lora: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config_path = Path(checkpoint_path) / "config.json"
    if config_path.exists():
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        if use_lora:
            from peft import PeftModel
            base = AutoModelForCausalLM.from_pretrained(
                MODEL_CFG.base_model,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            base.resize_token_embeddings(len(tokenizer))
            model = PeftModel.from_pretrained(base, checkpoint_path)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
    else:
        tokenizer = get_tokenizer()
        model = get_model(tokenizer, "scratch")
        state = torch.load(Path(checkpoint_path) / "model.pt", map_location="cpu")
        model.load_state_dict(state)

    model = model.to(device)
    model.eval()
    return model, tokenizer, device


# ─────────────────────────────────────────────
#  Response generation
# ─────────────────────────────────────────────

@torch.no_grad()
def generate_response(
    model,
    tokenizer,
    device,
    history: List[Tuple[str, str]],
    user_input: str,
    max_context_turns: int = 5,
) -> str:
    """
    Generate a response given conversation history.
    history: list of (user, bot) turn tuples
    """
    sep = tokenizer.sep_token or "<sep>"
    eos = tokenizer.eos_token or ""

    # Build context from recent turns
    context_parts = []
    for user_turn, bot_turn in history[-max_context_turns:]:
        context_parts.append(f"{user_turn} {sep} {bot_turn}")

    context_parts.append(user_input)
    context = f" {sep} ".join(context_parts)
    prompt  = f"{context} {sep}"

    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=DATA_CFG.max_input_length,
    )
    input_ids = enc["input_ids"].to(device)

    if isinstance(model, ChatbotGPT):
        out_ids = model.generate(
            input_ids,
            max_new_tokens=INFER_CFG.max_new_tokens,
            temperature=INFER_CFG.temperature,
            top_p=INFER_CFG.top_p,
            top_k=INFER_CFG.top_k,
            repetition_penalty=INFER_CFG.repetition_penalty,
            eos_token_id=tokenizer.eos_token_id,
        )
    else:
        out_ids = model.generate(
            input_ids,
            max_new_tokens=INFER_CFG.max_new_tokens,
            do_sample=INFER_CFG.do_sample,
            temperature=INFER_CFG.temperature,
            top_p=INFER_CFG.top_p,
            top_k=INFER_CFG.top_k,
            repetition_penalty=INFER_CFG.repetition_penalty,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_tokens = out_ids[0][input_ids.shape[1]:]
    response   = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # Fallback
    if not response:
        response = "I'm not sure I understand. Could you rephrase that?"

    return response


# ─────────────────────────────────────────────
#  Terminal CLI loop
# ─────────────────────────────────────────────

def cli_chat(model, tokenizer, device):
    print("\n" + "="*60)
    print("  🤖  Chatbot ready!  Type 'quit' or 'exit' to stop.")
    print("  Type 'reset' to clear conversation history.")
    print("="*60 + "\n")

    history: List[Tuple[str, str]] = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if user_input.lower() == "reset":
            history.clear()
            print("[Conversation history cleared]\n")
            continue

        response = generate_response(model, tokenizer, device, history, user_input)
        print(f"Bot: {response}\n")
        history.append((user_input, response))


# ─────────────────────────────────────────────
#  Gradio Web UI
# ─────────────────────────────────────────────

def gradio_ui(model, tokenizer, device):
    try:
        import gradio as gr
    except ImportError:
        print("Install gradio first:  pip install gradio")
        sys.exit(1)

    history_state = []

    def respond(message, chat_history):
        response = generate_response(
            model, tokenizer, device, history_state, message
        )
        history_state.append((message, response))
        chat_history.append((message, response))
        return "", chat_history

    def reset_history():
        history_state.clear()
        return [], []

    with gr.Blocks(
        title="Chatbot",
        theme=gr.themes.Soft(),
        css="""
        .chatbot { height: 500px; }
        footer { display: none !important; }
        """,
    ) as demo:
        gr.Markdown("# 🤖 Conversational AI Chatbot\nBuilt from scratch with PyTorch + Transformers")

        chatbot = gr.Chatbot(elem_classes="chatbot", label="Conversation")
        msg     = gr.Textbox(placeholder="Type your message...", show_label=False)

        with gr.Row():
            send_btn  = gr.Button("Send", variant="primary")
            reset_btn = gr.Button("Reset")

        with gr.Accordion("Generation settings", open=False):
            temperature  = gr.Slider(0.1, 2.0, value=INFER_CFG.temperature, label="Temperature")
            top_p_slider = gr.Slider(0.1, 1.0, value=INFER_CFG.top_p,        label="Top-p")
            max_tokens   = gr.Slider(10, 300,   value=INFER_CFG.max_new_tokens, step=10, label="Max tokens")

        msg.submit(respond, [msg, chatbot], [msg, chatbot])
        send_btn.click(respond,  [msg, chatbot], [msg, chatbot])
        reset_btn.click(reset_history, [], [chatbot, chatbot])

    demo.launch(share=False, server_port=7860)


# ─────────────────────────────────────────────
#  CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chat with trained model")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to checkpoint or model directory")
    parser.add_argument("--lora",       action="store_true",
                        help="Load as LoRA adapter")
    parser.add_argument("--ui",         action="store_true",
                        help="Launch Gradio web UI instead of CLI")
    args = parser.parse_args()

    print(f"Loading model from {args.checkpoint}...")
    model, tokenizer, device = load_for_inference(args.checkpoint, use_lora=args.lora)
    print(f"Model loaded on {device}")

    if args.ui:
        gradio_ui(model, tokenizer, device)
    else:
        cli_chat(model, tokenizer, device)
