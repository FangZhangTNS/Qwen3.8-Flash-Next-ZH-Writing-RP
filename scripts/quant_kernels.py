#!/usr/bin/env python3
"""GPU-accelerated quantization kernels for Qwen3.8-Flash-Next safetensors delivery.

Implements:
  1. PLE NVFP4 (E2M1 group-16 + E4M3 block scale + F32 weight_scale_2) matching
     vLLM v0.34.0 Qwen4ExpPLENvFp4EmbeddingMethod (unswizzled row-major).
  2. MoE W4A16_NVFP4 (ModelOpt NVFP4 group-16, shared gate/up weight_scale_2) with
     corpus_v3 imatrix activation-weighted scale optimization.
  3. MoE Calibrated W3A16 (compressed-tensors pack-quantized uint3b4, group-64,
     exact humming common_pack_weight<3> bit layout) with corpus_v3 imatrix
     activation-weighted BF16-aware optimal scale calibration (zero bare RTN).
"""
from __future__ import annotations

import ctypes
import re
import struct
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from slice_imatrix_gguf import read_raw_gguf

# E2M1 positive magnitudes indexed by 3-bit code 0..7
E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
# Midpoints between adjacent positive E2M1 levels (round-to-nearest-even ties handled cleanly)
E2M1_THRESH = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
FP4_MAX = 6.0
FP8_E4M3_MAX = 448.0


def set_working_set_limit(gb: int = 10) -> None:
    """Cap process working set on Windows to avoid starving system memory."""
    if not hasattr(ctypes, "windll"):
        return
    try:
        k32 = ctypes.windll.kernel32
        h = k32.GetCurrentProcess()
        lim = ctypes.c_size_t(gb * 1024 * 1024 * 1024)
        min_ws = ctypes.c_size_t(256 * 1024 * 1024)
        # QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x00000004 (soft cap 0x00000000 keeps OS happy)
        k32.SetProcessWorkingSetSizeEx(h, min_ws, lim, ctypes.c_uint32(0))
    except Exception:
        pass


def _e2m1_encode_nibbles(vals: torch.Tensor) -> torch.Tensor:
    """Encode float32 tensor into 4-bit E2M1 codes (uint8 in 0..15).

    Bit 3 is sign (1 for negative); bits 0..2 are magnitude index into E2M1_POS.
    """
    sign = (vals < 0).to(torch.uint8) << 3
    a = vals.abs()
    # Threshold comparison yields 0..7
    code = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a > 2.5).to(torch.uint8)
        + (a >= 3.5).to(torch.uint8)
        + (a > 5.0).to(torch.uint8)
    )
    # Canonicalize -0.0 to +0.0 (code 0 has sign 0)
    sign = torch.where(code == 0, torch.zeros_like(sign), sign)
    return sign | code


def _e2m1_decode_lut(device: torch.device) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=device,
    )
    return lut


@torch.no_grad()
def quantize_nvfp4_block16_gpu(
    w: torch.Tensor,
    scale2: Optional[float] = None,
    imp: Optional[torch.Tensor] = None,
    search_steps: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor [N, K] (K % 16 == 0) to NVFP4 (group-16).

    Convention (matches vLLM Qwen4ExpPLENvFp4EmbeddingMethod & ModelOpt W4A16_NVFP4):
      W_hat = e2m1(codes) * float(weight_scale_e4m3) * weight_scale_2_f32
    where weight_scale_2 = global_amax / (6.0 * 448.0).

    If `imp` ([K] float32 activation second moments) is provided, optimizes each
    group-16 FP8 E4M3 scale over `search_steps` clipping ratios to minimize
    activation-weighted reconstruction MSE.

    Returns:
      weight_u8: [N, K // 2] torch.uint8 (low nibble = even col, high = odd col)
      weight_scale: [N, K // 16] torch.float8_e4m3fn
      weight_scale_2: [1] torch.float32
    """
    assert w.ndim == 2 and w.shape[1] % 16 == 0, f"Bad shape {tuple(w.shape)}"
    device = w.device
    N, K = w.shape
    wf = w.float()

    if scale2 is None:
        g_amax = float(wf.abs().max().item())
        scale2_val = max(g_amax / (FP4_MAX * FP8_E4M3_MAX), 1e-12)
    else:
        scale2_val = max(float(scale2), 1e-12)

    blocks = wf.view(N, K // 16, 16)  # [N, G, 16]
    b_amax = blocks.abs().amax(dim=-1)  # [N, G]
    base_s_fp8_val = (b_amax / (FP4_MAX * scale2_val)).clamp(min=0.0, max=FP8_E4M3_MAX)

    if imp is not None and search_steps > 1:
        imp_b = imp.to(device=device, dtype=torch.float32).view(1, K // 16, 16)
        lut = _e2m1_decode_lut(device)
        # Candidate clipping multipliers around 1.0 (0.76 .. 1.06)
        alphas = torch.linspace(0.76, 1.06, search_steps, device=device, dtype=torch.float32)
        best_err = torch.full((N, K // 16), float("inf"), device=device, dtype=torch.float32)
        best_s_fp8 = base_s_fp8_val.to(torch.float8_e4m3fn)
        for alpha in alphas:
            cand_fp8 = (base_s_fp8_val * alpha).clamp(min=0.0, max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            eff = (cand_fp8.float() * scale2_val).unsqueeze(-1)  # [N, G, 1]
            safe_eff = torch.where(eff > 0, eff, torch.ones_like(eff))
            scaled = torch.where(eff > 0, blocks / safe_eff, torch.zeros_like(blocks))
            nib = _e2m1_encode_nibbles(scaled)
            recon = lut[nib.long()] * eff
            err = ((blocks - recon).square() * imp_b).sum(dim=-1)  # [N, G]
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s_fp8 = torch.where(better, cand_fp8, best_s_fp8)
        weight_scale = best_s_fp8
    else:
        weight_scale = base_s_fp8_val.to(torch.float8_e4m3fn)

    eff = (weight_scale.float() * scale2_val).unsqueeze(-1)
    safe_eff = torch.where(eff > 0, eff, torch.ones_like(eff))
    scaled = torch.where(eff > 0, blocks / safe_eff, torch.zeros_like(blocks))
    nibbles = _e2m1_encode_nibbles(scaled).view(N, K // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    weight_scale_2 = torch.tensor([scale2_val], dtype=torch.float32, device=device)
    return packed.contiguous(), weight_scale.contiguous(), weight_scale_2


@torch.no_grad()
def dequantize_nvfp4_block16_gpu(
    weight_u8: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
) -> torch.Tensor:
    """Dequantize NVFP4 [N, K//2] U8 -> [N, K] float32 (exact vLLM formula)."""
    device = weight_u8.device
    lut = _e2m1_decode_lut(device)
    N, K2 = weight_u8.shape
    lo = (weight_u8 & 0x0F).long()
    hi = ((weight_u8 >> 4) & 0x0F).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).view(N, K2 * 2 // 16, 16)
    s = weight_scale.float().unsqueeze(-1) * weight_scale_2.float().reshape(1, 1, 1)
    return (vals * s).view(N, K2 * 2)


@torch.no_grad()
def pack_uint3_humming_gpu(q_u8: torch.Tensor) -> torch.Tensor:
    """Pack uint8 values in 0..7 of shape [..., K] (K % 32 == 0) into int32 [..., K*3//32].

    Matches humming/include/humming/kernel/pack_weight.cuh common_pack_weight<3> bit-for-bit:
    Every 32 3-bit values -> 3 uint32 words (96 bits, LSB-first bitstream).
    """
    assert q_u8.shape[-1] % 32 == 0, f"K={q_u8.shape[-1]} not divisible by 32"
    orig_prefix = q_u8.shape[:-1]
    K = q_u8.shape[-1]
    # Reshape to [M, K//32, 32] in int64 to avoid int32 sign-shift quirks
    q = (q_u8.to(torch.int64) & 0x7).reshape(-1, K // 32, 32)
    w0 = torch.zeros(q.shape[:2], dtype=torch.int64, device=q.device)
    w1 = torch.zeros(q.shape[:2], dtype=torch.int64, device=q.device)
    w2 = torch.zeros(q.shape[:2], dtype=torch.int64, device=q.device)
    words = [w0, w1, w2]
    for i in range(32):
        idx = i * 3
        widx = idx // 32
        boff = idx % 32
        v = q[..., i]
        words[widx] = words[widx] | ((v << boff) & 0xFFFFFFFF)
        if boff + 3 > 32:
            p1 = 32 - boff
            words[widx + 1] = words[widx + 1] | (v >> p1)
    out_u32 = torch.stack(words, dim=-1).reshape(*orig_prefix, K * 3 // 32)
    # Reinterpret low 32 bits as signed int32 (exact two's complement bit pattern)
    out_i32 = (out_u32 & 0xFFFFFFFF).to(torch.uint32).view(torch.int32)
    return out_i32.contiguous()


@torch.no_grad()
def unpack_uint3_humming_gpu(packed_i32: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_uint3_humming_gpu: [..., K*3//32] int32 -> [..., K] uint8 (0..7)."""
    assert packed_i32.shape[-1] % 3 == 0
    orig_prefix = packed_i32.shape[:-1]
    n_blocks = packed_i32.shape[-1] // 3
    w = packed_i32.view(torch.uint32).to(torch.int64).reshape(-1, n_blocks, 3)
    out = torch.empty((w.shape[0], n_blocks, 32), dtype=torch.uint8, device=w.device)
    for i in range(32):
        idx = i * 3
        widx = idx // 32
        boff = idx % 32
        p1 = min(32 - boff, 3)
        p2 = 3 - p1
        val = (w[..., widx] >> boff) & ((1 << p1) - 1)
        if p2 > 0:
            val = val | ((w[..., widx + 1] & ((1 << p2) - 1)) << p1)
        out[..., i] = val.to(torch.uint8)
    return out.reshape(*orig_prefix, n_blocks * 32).contiguous()


@torch.no_grad()
def quantize_w3a16_calibrated_gpu(
    w: torch.Tensor,
    imp: torch.Tensor,
    group_size: int = 64,
    search_steps: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calibrated W3A16 (uint3b4 symmetric: q in {-4..+3}, stored u = q + 4 in {0..7}).

    Uses corpus_v3 activation second moments `imp` ([K] float32) to search
    optimal per-group BF16 scales minimizing sum_k imp[k] * (w[k] - q*s)^2.
    NO bare RTN.

    Returns:
      weight_packed: [N, K*3//32] torch.int32
      weight_scale:  [N, K//group_size] torch.bfloat16
      weight_shape:  [2] torch.int64 ([N, K])
    """
    assert w.ndim == 2 and w.shape[1] % group_size == 0 and w.shape[1] % 32 == 0
    device = w.device
    N, K = w.shape
    G = K // group_size
    wf = w.float().view(N, G, group_size)
    imp_g = imp.to(device=device, dtype=torch.float32).view(1, G, group_size)

    # Tighter initial scale accounting for asymmetric range [-4, +3]
    pos_max = wf.clamp(min=0.0).amax(dim=-1) / 3.0
    neg_max = (-wf.clamp(max=0.0)).amax(dim=-1) / 4.0
    base_s = torch.maximum(pos_max, neg_max).clamp(min=1e-12)  # [N, G]

    # Wide grid covering heavy outlier clipping (0.22..0.60) + fine clipping (0.60..1.05)
    alphas = torch.cat([
        torch.linspace(0.22, 0.58, max(search_steps // 3, 1), device=device, dtype=torch.float32),
        torch.linspace(0.60, 1.05, max(search_steps - search_steps // 3, 1), device=device, dtype=torch.float32),
    ]) if search_steps > 1 else torch.tensor([1.0], device=device, dtype=torch.float32)

    best_err = torch.full((N, G), float("inf"), device=device, dtype=torch.float32)
    best_s_bf16 = base_s.to(torch.bfloat16)

    for alpha in alphas:
        cand_bf16 = (base_s * alpha).to(torch.bfloat16)
        s = cand_bf16.float().unsqueeze(-1)
        safe_s = torch.where(s > 0, s, torch.ones_like(s))
        q = torch.where(s > 0, torch.round(wf / safe_s).clamp(-4.0, 3.0), torch.zeros_like(wf))
        recon = q * s
        err = ((wf - recon).square() * imp_g).sum(dim=-1)  # [N, G]
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s_bf16 = torch.where(better, cand_bf16, best_s_bf16)

    # 2-step weighted least-squares (Lloyd-Max) scale refinement when calibrated
    if search_steps > 1:
        for _ in range(2):
            s = best_s_bf16.float().unsqueeze(-1)
            safe_s = torch.where(s > 0, s, torch.ones_like(s))
            q = torch.where(s > 0, torch.round(wf / safe_s).clamp(-4.0, 3.0), torch.zeros_like(wf))
            num = (imp_g * wf * q).sum(dim=-1)
            den = (imp_g * q.square()).sum(dim=-1)
            cand_s = torch.where(den > 1e-12, (num / den.clamp(min=1e-12)).clamp(min=0.0), best_s_bf16.float()).to(torch.bfloat16)
            s2 = cand_s.float().unsqueeze(-1)
            safe_s2 = torch.where(s2 > 0, s2, torch.ones_like(s2))
            q2 = torch.where(s2 > 0, torch.round(wf / safe_s2).clamp(-4.0, 3.0), torch.zeros_like(wf))
            err2 = ((wf - q2 * s2).square() * imp_g).sum(dim=-1)
            better = err2 < best_err
            best_err = torch.where(better, err2, best_err)
            best_s_bf16 = torch.where(better, cand_s, best_s_bf16)

    s_final = best_s_bf16.float().unsqueeze(-1)
    safe_s = torch.where(s_final > 0, s_final, torch.ones_like(s_final))
    q_signed = torch.where(
        s_final > 0, torch.round(wf / safe_s).clamp(-4.0, 3.0), torch.zeros_like(wf)
    ).to(torch.int16)
    u_codes = (q_signed + 4).to(torch.uint8).view(N, K)  # 0..7, midpoint=4
    weight_packed = pack_uint3_humming_gpu(u_codes)
    weight_shape = torch.tensor([N, K], dtype=torch.int64, device=device)
    return weight_packed, best_s_bf16.contiguous(), weight_shape


@torch.no_grad()
def dequantize_w3a16_humming_gpu(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    u = unpack_uint3_humming_gpu(weight_packed).float() - 4.0
    N, K = u.shape
    s = weight_scale.float().unsqueeze(-1)
    return (u.view(N, K // group_size, group_size) * s).view(N, K)


_IMX_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\.(in_sum2|counts)$")


def load_imatrix_experts(imx_path: Path) -> Dict[int, Dict[str, np.ndarray]]:
    """Load per-layer, per-projection, per-expert activation second moments [k, H] float32.

    Returns dict: imp[layer][proj] -> np.ndarray of shape [k, H], dtype float32,
    where proj in ('gate', 'up', 'down') and values are in_sum2 / max(counts, 1),
    normalized per expert (mean=1.0), falling back to ones if count==0.
    """
    _, _, _, tensors, data_start = read_raw_gguf(imx_path)
    raw_sum2: Dict[Tuple[int, str], np.ndarray] = {}
    raw_cnt: Dict[Tuple[int, str], np.ndarray] = {}
    with imx_path.open("rb") as f:
        for t in tensors:
            m = _IMX_RE.match(t.name)
            if not m:
                continue
            il, proj, kind = int(m.group(1)), m.group(2), m.group(3)
            # GGUF stores [ne0, ne1] = [H, k] in Fortran order -> C order [k, H]
            h_dim, k_dim = int(t.shape[0]), int(t.shape[1])
            f.seek(data_start + t.offset)
            arr = np.frombuffer(f.read(h_dim * k_dim * 4), dtype=np.float32).reshape(k_dim, h_dim).copy()
            if kind == "in_sum2":
                raw_sum2[(il, proj)] = arr
            else:
                raw_cnt[(il, proj)] = arr

    imp: Dict[int, Dict[str, np.ndarray]] = {}
    for (il, proj), s2 in raw_sum2.items():
        cnt = raw_cnt[(il, proj)]  # [k, 1]
        # Compute mean squared activation per channel; fallback to uniform 1.0 when count==0 or sum==0
        denom = np.maximum(cnt, 1.0)
        d = np.maximum(s2 / denom, 0.0)
        row_mean = d.mean(axis=1, keepdims=True)
        d = np.where((cnt > 0) & (row_mean > 1e-12), d / np.maximum(row_mean, 1e-12), 1.0).astype(np.float32)
        # Add small ridge (1e-3) so zero-variance dead channels still keep bounded weights
        d = d + 1e-3
        imp.setdefault(il, {})[proj] = d
    return imp


def _self_test() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. Test uint3 bit-packing round-trip for every possible 3-bit pattern
    u = torch.randint(0, 8, (640, 2560), dtype=torch.uint8, device=dev)
    p = pack_uint3_humming_gpu(u)
    assert p.shape == (640, 240) and p.dtype == torch.int32
    u2 = unpack_uint3_humming_gpu(p)
    assert torch.equal(u, u2), "uint3 pack/unpack mismatch!"

    # 2. Test W3A16 calibrated beats naive RTN under non-uniform activation importance
    w = torch.randn(640, 2560, dtype=torch.bfloat16, device=dev) * 0.04
    # Inject a few salient channels with 100x higher activation variance and outliers on unimportant channels
    imp = torch.ones(2560, dtype=torch.float32, device=dev)
    imp[::16] = 100.0
    w[:, 1::16] *= 4.0  # unimportant outlier channels
    wp, ws, wsh = quantize_w3a16_calibrated_gpu(w, imp, group_size=64, search_steps=48)
    w_cal = dequantize_w3a16_humming_gpu(wp, ws, group_size=64)
    wp_rtn, ws_rtn, _ = quantize_w3a16_calibrated_gpu(w, torch.ones_like(imp), group_size=64, search_steps=1)
    w_rtn = dequantize_w3a16_humming_gpu(wp_rtn, ws_rtn, group_size=64)
    wf = w.float()
    err_cal = ((wf - w_cal).square() * imp).mean().item()
    err_rtn = ((wf - w_rtn).square() * imp).mean().item()
    assert err_cal < err_rtn * 0.85, f"Calibrated W3A16 ({err_cal:.6e}) did not beat RTN ({err_rtn:.6e})"

    # 3. Test NVFP4 block-16 round-trip & weighted MSE improvement
    w_u8, w_s, w_s2 = quantize_nvfp4_block16_gpu(w, imp=imp, search_steps=16)
    w_nv = dequantize_nvfp4_block16_gpu(w_u8, w_s, w_s2)
    w_u8_0, w_s_0, w_s2_0 = quantize_nvfp4_block16_gpu(w, imp=None, search_steps=1)
    w_nv_0 = dequantize_nvfp4_block16_gpu(w_u8_0, w_s_0, w_s2_0)
    err_nv_cal = ((wf - w_nv).square() * imp).mean().item()
    err_nv_rtn = ((wf - w_nv_0).square() * imp).mean().item()
    cos_nv = torch.nn.functional.cosine_similarity(wf.flatten(), w_nv.flatten(), dim=0).item()
    assert err_nv_cal <= err_nv_rtn and cos_nv > 0.99
    print(
        f"SELF_TEST PASS | uint3 exact=True | "
        f"W3A16 weighted MSE: cal={err_cal:.3e} vs rtn={err_rtn:.3e} ({(1 - err_cal/err_rtn)*100:.1f}% lower) | "
        f"NVFP4 weighted MSE: cal={err_nv_cal:.3e} vs rtn={err_nv_rtn:.3e}, cos={cos_nv:.5f}"
    )


if __name__ == "__main__":
    _self_test()
