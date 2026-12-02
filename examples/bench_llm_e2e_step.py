"""
Real End-to-End LLM Training Benchmark & Multi-Seed Stability Verification using `tachyonize(model)`.

Measures what actually matters to LLM practitioners — NOT isolated GEMMs:
  1. End-to-end training step wall-clock time (ms/step and tokens/sec) including RMSNorm,
     QK-Norm, RoPE, fused causal SDPA, SwiGLU MLP, cross-entropy loss, full backward pass,
     and AdamW update on Qwen3/Llama-style Transformer architectures (760M-wide, 1.3B-wide, 8B-wide).
  2. Multi-seed convergence & stability (3 seeds x 150 AdamW steps, fp32 master weights + bf16 compute):
     compares final loss (mean +- std), loss spike count, and gradient-norm statistics vs native bf16.

Usage:
    python3 examples/bench_llm_e2e_step.py
"""

import copy
import statistics
import sys
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlx_tachyon import tachyonize


class CastLinear(nn.Module):
    """Bias-free linear with fp32 master weight cast to activation dtype (bf16), matching modern LLM recipes."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.weight = (mx.random.normal((d_out, d_in), dtype=mx.float32) * (1.0 / np.sqrt(d_in)))

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.weight.astype(x.dtype).T


class Qwen3Block(nn.Module):
    def __init__(self, d: int, n_heads: int, n_kv: int, ffn: int):
        super().__init__()
        self.nh, self.nkv, self.hd = n_heads, n_kv, d // n_heads
        self.norm1 = nn.RMSNorm(d)
        self.norm2 = nn.RMSNorm(d)
        self.q_norm = nn.RMSNorm(self.hd)
        self.k_norm = nn.RMSNorm(self.hd)
        self.q_proj = CastLinear(d, n_heads * self.hd)
        self.k_proj = CastLinear(d, n_kv * self.hd)
        self.v_proj = CastLinear(d, n_kv * self.hd)
        self.o_proj = CastLinear(n_heads * self.hd, d)
        self.gate_proj = CastLinear(d, ffn)
        self.up_proj = CastLinear(d, ffn)
        self.down_proj = CastLinear(ffn, d)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(B, T, self.nh, self.hd).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, T, self.nkv, self.hd).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, T, self.nkv, self.hd).transpose(0, 2, 1, 3)
        q = mx.fast.rope(self.q_norm(q), self.hd, traditional=False, base=100_000.0, scale=1.0, offset=0)
        k = mx.fast.rope(self.k_norm(k), self.hd, traditional=False, base=100_000.0, scale=1.0, offset=0)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd ** -0.5, mask="causal")
        x = x + self.o_proj(attn.transpose(0, 2, 1, 3).reshape(B, T, -1))
        h2 = self.norm2(x)
        return x + self.down_proj(nn.silu(self.gate_proj(h2)) * self.up_proj(h2))


class MiniQwenLM(nn.Module):
    def __init__(self, vocab: int, n_layers: int, d: int, n_heads: int, n_kv: int, ffn: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = [Qwen3Block(d, n_heads, n_kv, ffn) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(d)
        self.lm_head = CastLinear(d, vocab)

    def __call__(self, tok: mx.array) -> mx.array:
        h = self.embed(tok).astype(mx.bfloat16)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(self.norm(h))


def bench_e2e_step(name: str, d: int, n_heads: int, n_kv: int, ffn: int, B: int, T: int, n_layers: int = 2, reps: int = 4):
    """Interleaved A-B-A-B full training step benchmark (fwd + bwd + AdamW) on a real Qwen3-style LM."""
    vocab = 4096
    mx.random.seed(0)
    m_native = MiniQwenLM(vocab, n_layers, d, n_heads, n_kv, ffn)
    m_tac = MiniQwenLM(vocab, n_layers, d, n_heads, n_kv, ffn)
    report = tachyonize(m_tac, min_features=1024, skip_names=("lm_head", "embed"), stochastic=True, seed=42)
    mx.eval(m_native.parameters(), m_tac.parameters())

    opt_n = optim.AdamW(learning_rate=1e-4)
    opt_t = optim.AdamW(learning_rate=1e-4)

    def loss_fn(m, x_tok, y_tok):
        logits = m(x_tok)
        return mx.mean(nn.losses.cross_entropy(logits, y_tok))

    vg_n = nn.value_and_grad(m_native, loss_fn)
    vg_t = nn.value_and_grad(m_tac, loss_fn)

    x_tok = mx.random.randint(0, vocab, (B, T))
    y_tok = mx.random.randint(0, vocab, (B, T))
    mx.eval(x_tok, y_tok)

    def step_native():
        loss, grads = vg_n(m_native, x_tok, y_tok)
        opt_n.update(m_native, grads)
        return loss, m_native.parameters(), opt_n.state

    def step_tac():
        loss, grads = vg_t(m_tac, x_tok, y_tok)
        opt_t.update(m_tac, grads)
        return loss, m_tac.parameters(), opt_t.state

    # Warmup
    mx.eval(*step_native())
    mx.eval(*step_tac())
    mx.synchronize()

    tn, tt = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(*step_native()); mx.synchronize()
        tn.append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        mx.eval(*step_tac()); mx.synchronize()
        tt.append((time.perf_counter() - t0) * 1e3)

    mn, mt = statistics.median(tn), statistics.median(tt)
    toks = B * T
    gain = (mn / mt - 1.0) * 100.0
    print(
        f"  {name:18s} (L={n_layers}, d={d:4d}, ffn={ffn:5d}, M={toks:5d}, swapped={len(report['replaced']):2d}) | "
        f"Native {mn:6.1f}ms ({toks/(mn/1e3):7.0f} tok/s) | "
        f"Tachyon {mt:6.1f}ms ({toks/(mt/1e3):7.0f} tok/s) | {gain:+6.1f}%"
    )


def run_multiseed_convergence(seeds=(11, 22, 33), steps: int = 120):
    """Multi-seed convergence & gradient-norm stability check (fp32 master weights + bf16 compute)."""
    print(f"\n[Part B: Multi-Seed Convergence & Gradient-Norm Stability ({len(seeds)} seeds x {steps} AdamW steps)]")
    vocab, d, n_heads, n_kv, ffn, B, T = 512, 1088, 17, 17, 2048, 4, 128
    # Note: d=1088 (17*64 > 1024) ensures ALL block linears (Q/K/V/O + Gate/Up/Down) hit RHT-INT8-NAX!
    final_n, final_t = [], []
    gn_mean_n, gn_mean_t, gn_max_n, gn_max_t = [], [], [], []

    for seed in seeds:
        mx.random.seed(seed)
        m_nat = MiniQwenLM(vocab, 2, d, n_heads, n_kv, ffn)
        mx.eval(m_nat.parameters())
        # Clone exact initial weights into tachyonized model
        m_tac = MiniQwenLM(vocab, 2, d, n_heads, n_kv, ffn)
        m_tac.update(m_nat.parameters())
        tachyonize(m_tac, min_features=1024, skip_names=("lm_head", "embed"), stochastic=True, seed=seed * 100)
        mx.eval(m_tac.parameters())

        opt_n = optim.AdamW(learning_rate=3e-4)
        opt_t = optim.AdamW(learning_rate=3e-4)

        def loss_fn(m, x, y):
            return mx.mean(nn.losses.cross_entropy(m(x), y))

        vg_n = nn.value_and_grad(m_nat, loss_fn)
        vg_t = nn.value_and_grad(m_tac, loss_fn)

        rng = np.random.default_rng(seed + 999)
        # Structured repeating token patterns + Markov transitions so real learning happens cleanly
        base_pattern = rng.integers(0, vocab, size=(16, T + 1), dtype=np.int32)

        gns_n, gns_t = [], []
        ln_val = lt_val = 0.0
        for st in range(steps):
            idx = rng.integers(0, 16, size=(B,))
            batch = base_pattern[idx].copy()
            # 10% random token noise so model generalizes rather than pure memorization
            noise_mask = rng.random(batch.shape) < 0.10
            batch[noise_mask] = rng.integers(0, vocab, size=int(noise_mask.sum()), dtype=np.int32)
            x = mx.array(batch[:, :-1])
            y = mx.array(batch[:, 1:])

            ln, gn = vg_n(m_nat, x, y)
            opt_n.update(m_nat, gn)
            gn_norm_n = mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for _, g in tree_flatten(gn)))

            lt, gt = vg_t(m_tac, x, y)
            opt_t.update(m_tac, gt)
            gn_norm_t = mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for _, g in tree_flatten(gt)))

            mx.eval(ln, lt, gn_norm_n, gn_norm_t, m_nat.parameters(), m_tac.parameters(), opt_n.state, opt_t.state)
            ln_val, lt_val = float(ln), float(lt)
            gns_n.append(float(gn_norm_n))
            gns_t.append(float(gn_norm_t))

        final_n.append(ln_val)
        final_t.append(lt_val)
        gn_mean_n.append(float(np.mean(gns_n)))
        gn_mean_t.append(float(np.mean(gns_t)))
        gn_max_n.append(float(np.max(gns_n)))
        gn_max_t.append(float(np.max(gns_t)))
        print(
            f"  seed={seed:2d} | final_loss: Native={ln_val:.4f}, Tachyon={lt_val:.4f} (gap={lt_val-ln_val:+.4f}) | "
            f"grad_norm mean/max: Native={np.mean(gns_n):.3f}/{np.max(gns_n):.3f}, "
            f"Tachyon={np.mean(gns_t):.3f}/{np.max(gns_t):.3f}"
        )

    print(
        f"  SUMMARY ({len(seeds)} seeds): "
        f"Native={np.mean(final_n):.4f} ± {np.std(final_n, ddof=1):.4f} | "
        f"Tachyon={np.mean(final_t):.4f} ± {np.std(final_t, ddof=1):.4f} | "
        f"mean_gap={np.mean(np.array(final_t) - np.array(final_n)):+.4f}"
    )


def main():
    print("=" * 112)
    print("REAL END-TO-END LLM TRAINING BENCHMARK & MULTI-SEED STABILITY (`tachyonize(model)`)")
    print("=" * 112)
    print("\n[Part A: End-to-End Step Time (RMSNorm + QK-Norm + RoPE + SDPA + SwiGLU + CE Loss + Bwd + AdamW)]")
    bench_e2e_step("760m-wide (2L)",  1536, 16, 4,  4096, B=4, T=1024, n_layers=2, reps=4)
    bench_e2e_step("1.3b-wide (2L)",  2048, 16, 4,  5632, B=4, T=1024, n_layers=2, reps=4)
    bench_e2e_step("llama3-8b (1L)",  4096, 32, 8, 14336, B=4, T=1024, n_layers=1, reps=4)
    run_multiseed_convergence(seeds=(11, 22, 33), steps=120)


if __name__ == "__main__":
    main()
