#!/usr/bin/env python3
"""Per-shape tuning of the WMMA GEMM backend on RDNA3.5 (gfx1152).

Parses the 21 kernel configs from rocm/wmma_gemm_table.cuh, replays every
(m, n, k, out dtype) shape seen in a `EXL3_ROCM_WMMA_GEMM_TRACE=1` run through
ext.hgemm with each eligible config pinned (EXL3_ROCM_WMMA_GEMM=2 +
EXL3_ROCM_WMMA_GEMM_CFG=i), times hipBLAS as the baseline and prints the best
config per shape plus a C++ initializer for a gfx1152 table.

Usage:
    EXL3_ROCM_WMMA_GEMM_TRACE=1 python ... 2> trace.txt   # collect shapes
    python tools/tune_wmma.py trace.txt [--reps 5] [--out table.inc]
"""
import os, re, sys, argparse, importlib.util

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_so = [f for f in os.listdir(REPO) if f.startswith('exllamav3_ext') and f.endswith('.so')][0]
_spec = importlib.util.spec_from_file_location('exllamav3_ext', os.path.join(REPO, _so))
ext = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ext)

TABLE_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'exllamav3', 'exllamav3_ext', 'rocm', 'wmma_gemm_table.cuh')

def parse_cfgs():
    txt = open(TABLE_SRC).read()
    body = txt.split('exl3_wmma_cfgs[21] =')[1].split('};')[0]
    cfgs = []
    for m in re.finditer(r'\{\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),', body):
        wm, wn, wtm, wtn, ks, sb, sw, bits, am = map(int, m.groups())
        cfgs.append(dict(i = len(cfgs), warps_m = wm, warps_n = wn, warp_tile_m = wtm,
                         warp_tile_n = wtn, k_slices = ks, arch_mask = am))
    return cfgs

def parse_shapes(path):
    shapes = set()
    pat = re.compile(r'm=(\d+) n=(\d+) k=(\d+) out=(fp32|fp16)')
    for line in open(path):
        m = pat.search(line)
        if m:
            mm, nn, kk, dt = m.groups()
            shapes.add((int(mm), int(nn), int(kk), dt))
    # drop the narrow GEMV shapes the WMMA backend never sees
    return sorted(s for s in shapes if s[1] > 8)

def time_call(fn, reps):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    best = float('inf')
    for _ in range(reps):
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        best = min(best, ev0.elapsed_time(ev1))
    return best

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--reps', type = int, default = 5)
    ap.add_argument('--out', default = None)
    args = ap.parse_args()

    cfgs = parse_cfgs()
    shapes = parse_shapes(args.trace)
    print(f"{len(cfgs)} configs, {len(shapes)} shapes", file = sys.stderr)
    torch.manual_seed(0)
    dev = 'cuda'
    entries = []
    for (m, n, k, dt) in shapes:
        a = torch.randn(m, k, device = dev, dtype = torch.half)
        b = torch.randn(k, n, device = dev, dtype = torch.half)
        c = torch.empty(m, n, device = dev, dtype = torch.float if dt == 'fp32' else torch.half)
        call = lambda: ext.hgemm(a, b, c)
        os.environ['EXL3_ROCM_WMMA_GEMM'] = '0'
        t_base = time_call(call, args.reps)
        best = (t_base, None)
        for cfg in cfgs:
            if not (cfg['arch_mask'] & 1):
                continue
            if k % (cfg['k_slices'] * 16) or n % 8:
                continue
            os.environ['EXL3_ROCM_WMMA_GEMM'] = '2'
            os.environ['EXL3_ROCM_WMMA_GEMM_CFG'] = str(cfg['i'])
            t = time_call(call, args.reps)
            if t < best[0]:
                best = (t, cfg['i'])
        os.environ.pop('EXL3_ROCM_WMMA_GEMM_CFG', None)
        route = 1 if dt == 'fp32' else 2
        print(f"m={m:5d} n={n:5d} k={k:4d} {dt}: hipblas {t_base:7.3f} ms  best cfg {best[1]} {best[0]:7.3f} ms  x{t_base / best[0]:5.2f}")
        if best[1] is not None and best[0] < t_base:
            entries.append((m, n, k, best[1], route, t_base / best[0]))

    entries.sort(key = lambda e: (e[2], e[0], e[1]))
    lines = [f"static const Exl3WmmaEntry exl3_wmma_entries_gfx1152[{len(entries)}] =", "{"]
    lines += [f"    {{ {m}, {n}, {k}, {cfg}, {route} }}," for m, n, k, cfg, route, _ in entries]
    lines.append("};")
    out = "\n".join(lines) + "\n"
    if args.out:
        open(args.out, 'w').write(out)
    print(out, file = sys.stderr if args.out else sys.stdout)
    total = sum(s for *_, s in entries) / max(len(entries), 1)
    print(f"{len(entries)} routed entries, mean speedup over hipBLAS x{total:.2f}", file = sys.stderr)

if __name__ == '__main__':
    main()
