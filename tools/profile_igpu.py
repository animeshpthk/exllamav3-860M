#!/usr/bin/env python3
"""Prefill/decode baseline for one model through the exllamav3 API.

Loads a model, runs a fixed PP-token prefill followed by TG decode steps and
prints the per-phase rate. It is the baseline a rocprofv3 kernel trace is
attributed to, not a benchmark harness: one shape, one repetition, no warmup
beyond the prefill itself, and the content of the prompt is irrelevant.

Usage:
    python tools/profile_igpu.py MODEL_DIR [pp] [tg] [depth]   (or set EXL3_MODEL_DIR)
"""
import os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.quant import CacheLayer_quant

# EXL3_CACHE_BITS=8 (or 6, 4) runs the KV cache quantized instead of FP16
CACHE_BITS = int(os.environ.get("EXL3_CACHE_BITS", "0"))

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EXL3_MODEL_DIR")
if not MODEL_DIR:
    print("Usage: python tools/profile_igpu.py MODEL_DIR [pp] [tg] [depth]  (or set EXL3_MODEL_DIR)", file = sys.stderr)
    sys.exit(1)
PP = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
TG = int(sys.argv[3]) if len(sys.argv) > 3 else 128
DEPTH = int(sys.argv[4]) if len(sys.argv) > 4 else 0
SEQ = max(2048, ((DEPTH + PP + TG + 64 + 255) // 256) * 256)

config = Config.from_directory(MODEL_DIR)
config.max_seq_len = SEQ
model = Model.from_config(config)
cache = Cache(model, max_num_tokens = SEQ, **(
    dict(layer_type = CacheLayer_quant, k_bits = CACHE_BITS, v_bits = CACHE_BITS)
    if CACHE_BITS else {}))
model.load(progressbar = False)
tok = Tokenizer.from_config(config)
gen = Generator(model = model, cache = cache, tokenizer = tok)

sentence = "The quick brown fox jumps over the lazy dog. "
prompt = sentence
while len(tok.encode(prompt, add_bos = True)[0]) < DEPTH + PP:
    prompt += sentence
ids = tok.encode(prompt, add_bos = True)[0].tolist()[:DEPTH + PP]

if DEPTH:
    # Warm the prefix cache so the measured prefill starts at DEPTH tokens.
    gen.enqueue(Job(input_ids = [torch.tensor(ids[:DEPTH], dtype = torch.long).unsqueeze(0)], max_new_tokens = 1))
    while gen.num_remaining_jobs():
        gen.iterate()
    torch.cuda.synchronize()

gen.enqueue(Job(input_ids = [torch.tensor(ids, dtype = torch.long).unsqueeze(0)], max_new_tokens = TG))

torch.cuda.synchronize()
t0 = time.perf_counter()
first = None
steps = 0
while gen.num_remaining_jobs():
    gen.iterate()
    steps += 1
    if first is None:
        torch.cuda.synchronize()
        first = time.perf_counter() - t0
torch.cuda.synchronize()
total = time.perf_counter() - t0
print(f"PP {PP} @ depth {DEPTH}: prefill {first:.2f} s -> {PP / first:.1f} T/s")
print(f"TG {TG}: {total - first:.2f} s -> {TG / (total - first):.1f} T/s, {steps} iterations")
