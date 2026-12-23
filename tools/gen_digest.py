#!/usr/bin/env python3
"""Greedy token digest for A/B comparisons of one model across builds or env
switches: loads a model, generates a fixed number of greedy tokens from a
fixed prompt and prints the text, so two runs can be diffed.

Usage:
    python tools/gen_digest.py [model_dir] [tokens]
"""
import sys

sys.path.append('/var/home/fine/AI-slop/exllamav3/exllamav3')
import torch
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, GreedySampler

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else '/var/home/fine/AI-slop/exllamav3/models/Qwen4-35B-A3B-EXL3-KFC-3.50bpw'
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
