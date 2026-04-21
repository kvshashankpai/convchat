"""
model.py — Large-Scale Transformer Chatbot Architecture (from scratch)

Upgrades over original:
  - Group-Query Attention (GQA) — same as LLaMA-2 / Mistral, cuts KV-cache memory
  - Flash Attention 2 support (optional, falls back to manual attention)
  - Gradient checkpointing support
  - Scales from ~117M (small) to ~1.3B (xl) via config
  - RoPE, SwiGLU FFN, Pre-LayerNorm, Weight Tying — all preserved
"""

import math
import logging
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from config import MODEL_CFG, TRAIN_CFG

logger = logging.getLogger(__name__)

# Check for Flash Attention 2
_FLASH_AVAILABLE = False
if TRAIN_CFG.use_flash_attention:
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func
        _FLASH_AVAILABLE = True
        logger.info("✅ Flash Attention 2 is available and will be used.")
    except ImportError:
        logger.info("Flash Attention 2 not installed — using standard attention.")
        logger.info("  To install: pip install flash-attn --no-build-isolation")


# ──────────────────────────────────────────────────────────────────────────────
#  Rotary Positional Embeddings (RoPE)
# ──────────────────────────────────────────────────────────────────────────────

class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 4096, base: int = 10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(self, x: torch.Tensor, seq_len: int):
        if seq_len > self.cos_cached.shape[2]:
            self._build_cache(seq_len)
        return (
            self.cos_cached[:, :, :seq_len, :].to(x.dtype),
            self.sin_cached[:, :, :seq_len, :].to(x.dtype),
        )


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(q, k, cos, sin):
    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)
    return q, k


# ──────────────────────────────────────────────────────────────────────────────
#  Group-Query Attention (GQA)
#  n_head query heads share n_kv_head key/value heads (n_kv_head <= n_head)
#  When n_kv_head == n_head → standard Multi-Head Attention
#  When n_kv_head == 1      → Multi-Query Attention (MQA)
# ──────────────────────────────────────────────────────────────────────────────

class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        assert config.n_head % config.n_kv_head == 0

        self.n_head    = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd    = config.n_embd
        self.head_dim  = config.n_embd // config.n_head
        self.kv_dim    = self.head_dim * config.n_kv_head
        self.groups    = config.n_head // config.n_kv_head  # query groups per KV head

        # Separate projections for Q, K, V (so KV can be smaller)
        self.q_proj = nn.Linear(config.n_embd, config.n_embd,    bias=False)
        self.k_proj = nn.Linear(config.n_embd, self.kv_dim,      bias=False)
        self.v_proj = nn.Linear(config.n_embd, self.kv_dim,      bias=False)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd,    bias=False)

        self.attn_drop  = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=config.n_positions)

        # Causal mask buffer
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.n_positions, config.n_positions)).view(
                1, 1, config.n_positions, config.n_positions
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple] = None,
        use_cache: bool = False,
    ):
        B, T, C = x.shape

        q = self.q_proj(x)  # (B, T, n_embd)
        k = self.k_proj(x)  # (B, T, kv_dim)
        v = self.v_proj(x)  # (B, T, kv_dim)

        # Reshape
        q = q.view(B, T, self.n_head,    self.head_dim).transpose(1, 2)  # (B, n_head, T, d)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B, n_kv, T, d)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B, n_kv, T, d)

        # Apply RoPE
        cos, sin = self.rope(q, T)
        q, k = apply_rotary_emb(q, k, cos, sin)

        # KV cache
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        present = (k, v) if use_cache else None
        S = k.shape[2]

        # Expand KV heads to match Q heads (GQA expansion)
        # (B, n_kv, S, d) → (B, n_head, S, d)
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        # ── Flash Attention path ─────────────────────────────────────────
        if _FLASH_AVAILABLE and not use_cache and attention_mask is None:
            # flash_attn expects (B, T, n_head, head_dim)
            q_fa = q.transpose(1, 2)
            k_fa = k.transpose(1, 2)
            v_fa = v.transpose(1, 2)
            out = flash_attn_func(q_fa, k_fa, v_fa, causal=True)
            out = out.reshape(B, T, C)
        else:
            # ── Standard attention path ──────────────────────────────────
            scale = math.sqrt(self.head_dim)
            attn = (q @ k.transpose(-2, -1)) / scale      # (B, n_head, T, S)
            causal = self.causal_mask[:, :, :T, :S]
            attn = attn.masked_fill(causal == 0, float("-inf"))
            if attention_mask is not None:
                attn = attn + (1.0 - attention_mask[:, None, None, :].float()) * -1e9
            attn = F.softmax(attn.float(), dim=-1).to(q.dtype)
            attn = self.attn_drop(attn)
            out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)

        out = self.resid_drop(self.o_proj(out))
        return out, present


# ──────────────────────────────────────────────────────────────────────────────
#  SwiGLU Feed-Forward (same as LLaMA)
# ──────────────────────────────────────────────────────────────────────────────

class SwiGLUFFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        # LLaMA-style: hidden ≈ 2/3 × 4 × n_embd, rounded to multiple of 64
        hidden = int(config.n_embd * 8 / 3)
        hidden = (hidden + 63) // 64 * 64
        self.gate_proj = nn.Linear(config.n_embd, hidden, bias=False)
        self.up_proj   = nn.Linear(config.n_embd, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, config.n_embd, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.drop(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


# ──────────────────────────────────────────────────────────────────────────────
#  Transformer Block (with gradient checkpointing support)
# ──────────────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1  = nn.RMSNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = GroupedQueryAttention(config)
        self.ln2  = nn.RMSNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.ffn  = SwiGLUFFN(config)

    def forward(self, x, attention_mask=None, past_kv=None, use_cache=False):
        attn_out, present = self.attn(
            self.ln1(x), attention_mask=attention_mask,
            past_kv=past_kv, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, present

    def _forward_for_checkpoint(self, x, attention_mask):
        """Wrapper for torch.utils.checkpoint (no cache support)."""
        out, _ = self.forward(x, attention_mask=attention_mask, use_cache=False)
        return out


# ──────────────────────────────────────────────────────────────────────────────
#  Full Causal LM
# ──────────────────────────────────────────────────────────────────────────────

class ChatbotConfig:
    """Config namespace for the scratch model."""
    def __init__(self, **kwargs):
        self.vocab_size         = kwargs.get("vocab_size",         MODEL_CFG.vocab_size)
        self.n_embd             = kwargs.get("n_embd",             MODEL_CFG.n_embd)
        self.n_layer            = kwargs.get("n_layer",            MODEL_CFG.n_layer)
        self.n_head             = kwargs.get("n_head",             MODEL_CFG.n_head)
        self.n_kv_head          = kwargs.get("n_kv_head",          MODEL_CFG.n_kv_head)
        self.n_positions        = kwargs.get("n_positions",        MODEL_CFG.n_positions)
        self.dropout            = kwargs.get("dropout",            MODEL_CFG.dropout)
        self.layer_norm_epsilon = kwargs.get("layer_norm_epsilon", MODEL_CFG.layer_norm_epsilon)


class ChatbotGPT(nn.Module):
    """
    Large-scale GPT-style causal language model.
    Supports: GQA, Flash Attention 2, gradient checkpointing, weight tying.
    """

    def __init__(self, config: ChatbotConfig = None):
        super().__init__()
        cfg = config or ChatbotConfig()
        self.config = cfg
        self.gradient_checkpointing = False

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop       = nn.Dropout(cfg.dropout)
        self.blocks     = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f       = nn.RMSNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)
        self.lm_head    = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying
        self.token_emb.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # Scale init for residual stream (GPT-2 paper)
        for name, p in self.named_parameters():
            if "o_proj" in name or "down_proj" in name:
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        n_params = self.num_parameters()
        logger.info(f"ChatbotGPT: {n_params:,} parameters  (~{n_params/1e6:.0f}M)")

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True
        logger.info("Gradient checkpointing enabled.")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values=None,
        use_cache: bool = False,
    ):
        B, T = input_ids.shape
        x = self.drop(self.token_emb(input_ids))

        presents = []
        for i, block in enumerate(self.blocks):
            past_kv = past_key_values[i] if past_key_values else None

            if self.gradient_checkpointing and self.training and past_kv is None:
                # Gradient checkpointing: recompute activations during backward
                # Saves ~60% memory at cost of ~30% extra compute
                x = torch.utils.checkpoint.checkpoint(
                    block._forward_for_checkpoint,
                    x, attention_mask,
                    use_reentrant=False,
                )
                present = None
            else:
                x, present = block(
                    x, attention_mask=attention_mask,
                    past_kv=past_kv, use_cache=use_cache
                )

            if use_cache and present is not None:
                presents.append(present)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return {
            "loss": loss,
            "logits": logits,
            "past_key_values": presents if use_cache else None,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.3,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Top-p / top-k sampling with KV-cache for fast inference."""
        self.eval()
        generated = input_ids.clone()
        past_kv = None

        for step in range(max_new_tokens):
            if past_kv is None:
                inp = generated[:, -self.config.n_positions:]
            else:
                inp = generated[:, -1:]   # only last token when using cache

            out = self(inp, past_key_values=past_kv, use_cache=True)
            logits  = out["logits"][:, -1, :] / temperature
            past_kv = out["past_key_values"]

            # Repetition penalty
            if repetition_penalty != 1.0:
                for b in range(generated.shape[0]):
                    unique_toks = generated[b].unique()
                    logits[b, unique_toks] = torch.where(
                        logits[b, unique_toks] > 0,
                        logits[b, unique_toks] / repetition_penalty,
                        logits[b, unique_toks] * repetition_penalty,
                    )

            # Top-k
            if top_k > 0:
                kth_val = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
                logits = logits.masked_fill(logits < kth_val, float("-inf"))

            # Top-p (nucleus)
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[remove] = float("-inf")
                logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            generated = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return generated


# ──────────────────────────────────────────────────────────────────────────────
#  Model factory
# ──────────────────────────────────────────────────────────────────────────────

def get_model(tokenizer=None, model_name: str = None) -> ChatbotGPT:
    """
    Always returns a ChatbotGPT built from scratch.
    model_name is ignored (kept for API compatibility).
    """
    logger.info("Building ChatbotGPT from scratch...")
    config = ChatbotConfig()
    if tokenizer is not None:
        config.vocab_size = len(tokenizer)
    model = ChatbotGPT(config)

    if TRAIN_CFG.gradient_checkpointing:
        model.enable_gradient_checkpointing()

    return model


if __name__ == "__main__":
    from config import print_config
    print_config()

    cfg = ChatbotConfig(n_layer=2, n_embd=256, n_head=4, n_kv_head=2,
                        n_positions=128, vocab_size=50257)
    model = ChatbotGPT(cfg)
    model.enable_gradient_checkpointing()

    x = torch.randint(0, 50257, (2, 64))
    out = model(x, labels=x)
    print("Loss:", out["loss"].item())
    print("Logits:", out["logits"].shape)

    gen = model.generate(x[:1, :10], max_new_tokens=20, eos_token_id=50256)
    print("Generated shape:", gen.shape)
    print("✅ model.py OK")
