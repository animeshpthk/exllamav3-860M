"""
GatedResidual Triton fast path (gated_residual_triton.py): the K-contiguous gate weight layout
(EXL3_HC_GATE_KCONTIG=1) and the old coalesced layout (=0) must give bit-identical results.

gr_mix_triton unpacks upx_h (H, D // 4, RANK, 4) into a transient up_t for _gr_gate_4stream_kernel:
either K-contiguous (H, D, RANK) or coalesced (H, RANK, D). The two layouts differ only in memory
order, not in arithmetic order, so every intermediate and output must match bit for bit; both are
also checked against the fp32 torch reference so a wrong permutation cannot agree with itself.
"""

import pytest
import torch

import exllamav3.modules.gated_residual_triton as grt


def _reference(s0, w_h, proj_h, upx_h, eps, rank, proj_m, use_combine):
    R, H, D = s0.shape
    rmr = torch.rsqrt(s0.pow(2).mean(-1, keepdim = True) + eps)
    xw = s0 * rmr * w_h.float().unsqueeze(0)
    dm = (xw.reshape(R, H * D) @ proj_h[:proj_m].float().T) / H
    t = torch.nn.functional.silu(dm[:, :rank])
    post = 2.0 * torch.sigmoid(dm[:, rank:rank + H]) if use_combine else None
    up_t = upx_h.permute(0, 2, 1, 3).reshape(H, rank, D).float()
    g = torch.einsum("rk,hkd->rhd", t, up_t)
    mixed = (torch.sigmoid(g) * xw).mean(dim = 1).half()
    return post, mixed


def _rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()


@pytest.mark.parametrize("D, rank, use_combine, R", [
    (256, 64, False, 33),
    (1024, 320, True, 100),
    (2048, 256, True, 257),
])
def test_kcontig_matches_coalesced_and_reference(device, D, rank, use_combine, R, monkeypatch):
    monkeypatch.setattr(grt, "_GR_CUDA_ENABLE", False)
    H = 4
    M = rank + H
    Mpad = ((M + 63) // 64) * 64
    torch.manual_seed(R + D + rank)
    s0 = torch.randn((R, H, D), device = device, dtype = torch.float32) * 3.0
    w_h = torch.randn((H, D), device = device, dtype = torch.half) * 0.5 + 1.0
    proj_h = torch.randn((Mpad, H * D), device = device, dtype = torch.half) * 0.02
    upx_h = torch.randn((H, D // 4, rank, 4), device = device, dtype = torch.half) * 0.05

    out = {}
    for kcontig in (False, True):
        monkeypatch.setattr(grt, "_GR_GATE_KCONTIG", kcontig)
        s = s0.clone()
        post, mixed = grt.gr_mix_triton(s, w_h, proj_h, upx_h, 1e-6, rank, M, use_combine)
        out[kcontig] = (s, post, mixed)

    s_old, post_old, mixed_old = out[False]
    s_new, post_new, mixed_new = out[True]
    assert torch.equal(s_old, s_new)
    assert torch.equal(mixed_old, mixed_new)
    if use_combine:
        assert torch.equal(post_old, post_new)
    else:
        assert post_old is None and post_new is None

    post_ref, mixed_ref = _reference(s0, w_h, proj_h, upx_h, 1e-6, rank, M, use_combine)
    assert _rel(mixed_new, mixed_ref) < 3e-3
    if use_combine:
        assert _rel(post_new, post_ref) < 1e-3
