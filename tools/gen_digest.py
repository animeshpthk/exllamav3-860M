#!/usr/bin/env python3
"""Greedy token digest for A/B comparisons of one model across builds or env
switches: loads a model, generates a fixed number of greedy tokens from a
fixed prompt and prints the text, so two runs can be diffed.

Usage:
    python tools/gen_digest.py MODEL_DIR [tokens]   (or set EXL3_MODEL_DIR)
"""
import os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, GreedySampler

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EXL3_MODEL_DIR")
if not MODEL_DIR:
    print("Usage: python tools/gen_digest.py MODEL_DIR [tokens]  (or set EXL3_MODEL_DIR)", file = sys.stderr)
    sys.exit(1)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 24
SEQ = 2048

config = Config.from_directory(MODEL_DIR)
config.max_seq_len = SEQ
model = Model.from_config(config)
cache = Cache(model, max_num_tokens = SEQ)
model.load(progressbar = False)
tok = Tokenizer.from_config(config)
gen = Generator(model = model, cache = cache, tokenizer = tok)

prompt = "The quick brown fox jumps over the lazy dog. " * 8
out = gen.generate(prompt = prompt, max_new_tokens = N, sampler = GreedySampler(), add_bos = True)
print(repr(out))
