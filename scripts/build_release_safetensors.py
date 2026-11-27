#!/usr/bin/env python3
"""Production safetensors quantization pipeline for Qwen3.8-Flash-Next (k192 & k128).

Deliverables under <release_safetensors_dir>/:
  - _shared_ple_nvfp4/      : 8 PLE NVFP4 shards (~26.8 GiB), computed once from <src_bf16_dir>
  - qwen38-k192_v3-nvfp4/   : k192_v3 + W4A16_NVFP4 (group-16, corpus_v3 calibrated) + PLE NVFP4
  - qwen38-k128_v3-nvfp4/   : k128_v3 + W4A16_NVFP4 (group-16, corpus_v3 native calibrated) + PLE NVFP4
  - qwen38-k192_v3-w3a16/   : k192_v3 + Calibrated W3A16 (uint3b4, group-64, Humming) + PLE NVFP4
  - qwen38-k128_v3-w3a16/   : k128_v3 + Calibrated W3A16 (uint3b4, group-64, Humming) + PLE NVFP4

Invariants:
  - Target models omit all mtp.* tensors, preserve mtp_num_hidden_layers=1 in config.json
  - Sensitive layers (embed_tokens, lm_head, visual, hyper_connection, linear_attn,
    self_attn/QSA indexer, mlp.gate, shared_expert, non-shard PLE buffers/projections) kept BF16
  - Windows working set capped at 10 GiB via SetProcessWorkingSetSizeEx
  - Per-shard resumable with streaming SHA-256 manifest generation
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from quant_kernels import (
    FP4_MAX,
    FP8_E4M3_MAX,
    load_imatrix_experts,
    quantize_nvfp4_block16_gpu,
    quantize_w3a16_calibrated_gpu,
    set_working_set_limit,
)

SRC_DIR = Path(os.environ.get("QWEN38_SRC_DIR", "./src_bf16"))
RELEASE_ROOT = Path(os.environ.get("QWEN38_RELEASE_DIR", "./release_safetensors"))
SHARED_PLE_DIR = RELEASE_ROOT / "_shared_ple_nvfp4"

MASK_PATHS = {
    192: Path(os.environ.get("QWEN38_MASK_K192", "./masks/v3_M2d_k192.json")),
    128: Path(os.environ.get("QWEN38_MASK_K128", "./masks/v3_M2d_k128.json")),
}
IMX_PATHS = {
    192: Path(os.environ.get("QWEN38_IMX_K192", "./imatrix/v3_k192_imx.gguf")),
    128: Path(os.environ.get("QWEN38_IMX_K128", "./imatrix/v3_k128_native_imx.gguf")),
}

DTYPE_TO_ST = {
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.uint8: "U8",
    torch.float8_e4m3fn: "F8_E4M3",
}
ST_TO_TORCH = {v: k for k, v in DTYPE_TO_ST.items()}

PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
NUM_PLE_OUT_SHARDS = 8
PLE_PER_OUT_SHARD = 16  # 8 * 16 = 128 PLE shards
LAYERS_PER_SHARD = 4    # 48 / 4 = 12 backbone shards


def read_st_header(path: Path) -> Tuple[int, dict]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))


def load_src_tensor(src_dir: Path, weight_map: dict, hdr_cache: dict, key: str) -> torch.Tensor:
    fn = weight_map[key]
    if fn not in hdr_cache:
        hdr_cache[fn] = read_st_header(src_dir / fn)
    hdr_len, hdr = hdr_cache[fn]
    info = hdr[key]
    a, b = info["data_offsets"]
    with (src_dir / fn).open("rb") as f:
        f.seek(8 + hdr_len + a)
        raw = f.read(b - a)
    dt = ST_TO_TORCH[info["dtype"]]
    return torch.frombuffer(bytearray(raw), dtype=dt).reshape(info["shape"]).clone()


def write_safetensors_sha256(path: Path, tensors: Dict[str, torch.Tensor]) -> Tuple[int, str, List[str]]:
    """Write safetensors file atomically via .tmp -> rename, returning (tensor_bytes, sha256, keys)."""
    header: Dict[str, dict] = {"__metadata__": {"format": "pt"}}
    ordered_keys = sorted(tensors.keys())
    chunks: List[bytes] = []
    offset = 0
    for name in ordered_keys:
        t = tensors[name].detach().cpu().contiguous()
        st_dtype = DTYPE_TO_ST[t.dtype]
        raw = t.view(torch.uint8).numpy().tobytes()
        nbytes = len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        chunks.append(raw)
        offset += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    prefix_bytes = struct.pack("<Q", len(hdr_bytes))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".safetensors.tmp")
    h = hashlib.sha256()
    with tmp_path.open("wb") as f:
        f.write(prefix_bytes)
        h.update(prefix_bytes)
        f.write(hdr_bytes)
        h.update(hdr_bytes)
        for c in chunks:
            f.write(c)
            h.update(c)
    tmp_path.replace(path)
    return offset, h.hexdigest(), ordered_keys


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def copy_tokenizer_files(src_dir: Path, dst_dir: Path) -> None:
    for fn in [
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "generation_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ]:
        sp = src_dir / fn
        if sp.exists():
            shutil.copy2(sp, dst_dir / fn)


def stage_ple() -> None:
    """Quantize all 128 BF16 PLE shards (95.37 GiB) to 8 shared NVFP4 safetensors (~26.8 GiB)."""
    t0 = time.time()
    SHARED_PLE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = SHARED_PLE_DIR / "ple_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(meta.get("shards", {})) == NUM_PLE_OUT_SHARDS and all(
            (SHARED_PLE_DIR / fn).exists() for fn in meta["shards"]
        ):
            print(f"[PLE] Already complete at {SHARED_PLE_DIR}, skipping.")
            return

    dev = torch.device("cuda:0")
    weight_map = json.loads((SRC_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    hdr_cache: dict = {}

    # Pass 1: find exact global_amax across all 128 PLE shards
    print("[PLE] Pass 1/2: scanning global_amax across 128 PLE shards...")
    global_amax = 0.0
    for i in range(128):
        k = f"{PLE_PREFIX}.shard_{i}.weight"
        fn = weight_map[k]
        if fn not in hdr_cache:
            hdr_cache[fn] = read_st_header(SRC_DIR / fn)
        hdr_len, hdr = hdr_cache[fn]
        info = hdr[k]
        a, b = info["data_offsets"]
        rows, cols = info["shape"]
        assert cols == 160
        with (SRC_DIR / fn).open("rb") as f:
            f.seek(8 + hdr_len + a)
            chunk_rows = 262144
            rem = rows
            while rem > 0:
                cr = min(rem, chunk_rows)
                raw = f.read(cr * cols * 2)
                t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(cr, cols).to(dev)
                amax = float(t.float().abs().max().item())
                if amax > global_amax:
                    global_amax = amax
                rem -= cr
        if (i + 1) % 32 == 0:
            print(f"  scanned {i + 1}/128 shards, global_amax={global_amax:.6f} ({time.time() - t0:.1f}s)")

    scale2_val = max(global_amax / (FP4_MAX * FP8_E4M3_MAX), 1e-12)
    print(f"[PLE] global_amax={global_amax:.6f}, weight_scale_2={scale2_val:.10e}")

    # Pass 2: quantize 16 PLE shards per output file -> 8 files
    print("[PLE] Pass 2/2: quantizing 128 PLE shards to 8 NVFP4 safetensors files...")
    shards_meta = {}
    total_tensor_bytes = 0
    for out_idx in range(NUM_PLE_OUT_SHARDS):
        out_name = f"ple-{out_idx + 1:05d}-of-{NUM_PLE_OUT_SHARDS:05d}.safetensors"
        out_path = SHARED_PLE_DIR / out_name
        out_tensors: Dict[str, torch.Tensor] = {}
        start_s = out_idx * PLE_PER_OUT_SHARD
        end_s = start_s + PLE_PER_OUT_SHARD

        if out_idx == 0:
            out_tensors[f"{PLE_PREFIX}.weight_scale_2"] = torch.tensor([scale2_val], dtype=torch.float32)

        for i in range(start_s, end_s):
            k = f"{PLE_PREFIX}.shard_{i}.weight"
            fn = weight_map[k]
            hdr_len, hdr = hdr_cache[fn]
            info = hdr[k]
            a, b = info["data_offsets"]
            rows, cols = info["shape"]
            w_out = torch.empty((rows, cols // 2), dtype=torch.uint8)
            s_out = torch.empty((rows, cols // 16), dtype=torch.float8_e4m3fn)
            with (SRC_DIR / fn).open("rb") as f:
                f.seek(8 + hdr_len + a)
                chunk_rows = 262144
                pos = 0
                while pos < rows:
                    cr = min(rows - pos, chunk_rows)
                    raw = f.read(cr * cols * 2)
                    t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(cr, cols).to(dev)
                    pw, ps, _ = quantize_nvfp4_block16_gpu(t, scale2=scale2_val, imp=None, search_steps=1)
                    w_out[pos:pos + cr] = pw.cpu()
                    s_out[pos:pos + cr] = ps.cpu()
                    pos += cr
            out_tensors[f"{PLE_PREFIX}.shard_{i}.weight"] = w_out
            out_tensors[f"{PLE_PREFIX}.shard_{i}.weight_scale"] = s_out

        nbytes, digest, keys = write_safetensors_sha256(out_path, out_tensors)
        total_tensor_bytes += nbytes
        shards_meta[out_name] = {
            "tensor_bytes": nbytes,
            "file_bytes": out_path.stat().st_size,
            "sha256": digest,
            "keys": keys,
        }
        del out_tensors
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  wrote {out_name} ({nbytes / 1024**3:.3f} GiB, sha256={digest[:12]}...) [{time.time() - t0:.1f}s]")

    meta = {
        "global_amax": global_amax,
        "weight_scale_2": scale2_val,
        "total_tensor_bytes": total_tensor_bytes,
        "shards": shards_meta,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[PLE] COMPLETE: {total_tensor_bytes / 1024**3:.3f} GiB in {time.time() - t0:.1f}s")


def make_quant_config(fmt: str) -> dict:
    if fmt == "nvfp4":
        return {
            "quant_method": "modelopt_fp4",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "exclude_modules": [
                "lm_head",
                "*embed_tokens*",
                "*visual*",
                "*hyper_connection*",
                "*linear_attn*",
                "*self_attn*",
                "*mlp.gate",
                "*shared_expert*",
                "*ple*",
                "*mtp*",
            ],
        }
    elif fmt == "w3a16":
        return {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "quantization_status": "compressed",
            "global_compression_ratio": None,
            "ignore": [
                "lm_head",
                "re:.*embed_tokens.*",
                "re:.*visual.*",
                "re:.*hyper_connection.*",
                "re:.*linear_attn.*",
                "re:.*self_attn.*",
                "re:.*mlp\\.gate$",
                "re:.*shared_expert.*",
                "re:.*ple.*",
                "re:.*mtp.*",
            ],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 3,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": 64,
                        "dynamic": False,
                        "actorder": None,
                        "observer": "minmax",
                    },
                    "input_activations": None,
                    "output_activations": None,
                }
            },
        }
    raise ValueError(f"Unknown format: {fmt}")


def build_pair_for_format(fmt: str) -> None:
    """Single-pass read of <src_bf16_dir> -> produce BOTH k192 and k128 deliverables for `fmt`."""
    assert fmt in ("nvfp4", "w3a16")
    t0 = time.time()
    dev = torch.device("cuda:0")

    ple_meta_path = SHARED_PLE_DIR / "ple_meta.json"
    assert ple_meta_path.exists(), "Run --stage ple first!"
    ple_meta = json.loads(ple_meta_path.read_text(encoding="utf-8"))

    src_cfg = json.loads((SRC_DIR / "config.json").read_text(encoding="utf-8"))
    weight_map = json.loads((SRC_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    hdr_cache: dict = {}

    masks = {
        k: {int(il): v for il, v in json.loads(p.read_text(encoding="utf-8"))["layers"].items()}
        for k, p in MASK_PATHS.items()
    }
    imxs = {k: load_imatrix_experts(p) for k, p in IMX_PATHS.items()}

    out_dirs = {
        192: RELEASE_ROOT / f"qwen38-k192_v3-{fmt}",
        128: RELEASE_ROOT / f"qwen38-k128_v3-{fmt}",
    }
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # Total output shards per model:
    #   shard 1        : global weights (embed_tokens, lm_head, hyper_connection_mixer, norm, visual, non-shard PLE)
    #   shards 2..13   : 12 backbone shards (4 layers each, 48 layers total)
    #   shards 14..21  : 8 PLE NVFP4 shards (copied from _shared_ple_nvfp4)
    total_shards = 1 + (48 // LAYERS_PER_SHARD) + NUM_PLE_OUT_SHARDS  # 21
    state: Dict[int, dict] = {
        k: {"weight_map": {}, "total_size": 0, "sha256": {}} for k in (192, 128)
    }

    # --- Shard 1: global + visual + non-shard PLE tensors (identical BF16 for k192 & k128) ---
    s1_name = f"model-00001-of-{total_shards:05d}.safetensors"
    global_keys = [
        k for k in sorted(weight_map.keys())
        if not k.startswith("mtp.")
        and (
            not k.startswith("model.language_model.layers.")
            or (k.startswith("model.language_model.layers.1.ple.") and "shard_" not in k)
        )
    ]
    need_s1 = any(not (out_dirs[k] / s1_name).exists() for k in (192, 128))
    if need_s1:
        print(f"[{fmt}] Building global+visual+non-shard-PLE shard 1 ({len(global_keys)} tensors)...")
        g_tensors = {k: load_src_tensor(SRC_DIR, weight_map, hdr_cache, k) for k in global_keys}
        nbytes_192, dig_192, keys_192 = write_safetensors_sha256(out_dirs[192] / s1_name, g_tensors)
        shutil.copy2(out_dirs[192] / s1_name, out_dirs[128] / s1_name)
        del g_tensors
        gc.collect()
        for k in (192, 128):
            for tn in keys_192:
                state[k]["weight_map"][tn] = s1_name
            state[k]["total_size"] += nbytes_192
            state[k]["sha256"][s1_name] = dig_192
        print(f"  wrote {s1_name} ({nbytes_192 / 1024**3:.3f} GiB) [{time.time() - t0:.1f}s]")
    else:
        for k in (192, 128):
            _, hdr = read_st_header(out_dirs[k] / s1_name)
            nb = 0
            for tn, info in hdr.items():
                if tn == "__metadata__":
                    continue
                state[k]["weight_map"][tn] = s1_name
                nb += info["data_offsets"][1] - info["data_offsets"][0]
            state[k]["total_size"] += nb
            state[k]["sha256"][s1_name] = sha256_file(out_dirs[k] / s1_name)
        print(f"[{fmt}] Reused existing {s1_name}")

    # --- Shards 2..13: 12 groups of 4 layers each ---
    one_f32 = torch.tensor([1.0], dtype=torch.float32)
    for grp_idx in range(48 // LAYERS_PER_SHARD):
        shard_num = 2 + grp_idx
        sname = f"model-{shard_num:05d}-of-{total_shards:05d}.safetensors"
        l_start = grp_idx * LAYERS_PER_SHARD
        l_end = l_start + LAYERS_PER_SHARD

        done_k = [k for k in (192, 128) if (out_dirs[k] / sname).exists()]
        if len(done_k) == 2:
            for k in (192, 128):
                _, hdr = read_st_header(out_dirs[k] / sname)
                nb = 0
                for tn, info in hdr.items():
                    if tn == "__metadata__":
                        continue
                    state[k]["weight_map"][tn] = sname
                    nb += info["data_offsets"][1] - info["data_offsets"][0]
                state[k]["total_size"] += nb
                state[k]["sha256"][sname] = sha256_file(out_dirs[k] / sname)
            print(f"[{fmt}] Reused existing {sname} (layers {l_start}..{l_end - 1})")
            continue

        buf: Dict[int, Dict[str, torch.Tensor]] = {192: {}, 128: {}}
        for L in range(l_start, l_end):
            pref = f"model.language_model.layers.{L}."
            # Non-expert tensors in layer L
            for tn in sorted(weight_map.keys()):
                if not tn.startswith(pref):
                    continue
                rest = tn[len(pref):]
                if rest.startswith("ple.") or rest in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
                    continue
                t = load_src_tensor(SRC_DIR, weight_map, hdr_cache, tn)
                if rest == "mlp.gate.weight":
                    for k in (192, 128):
                        sel = torch.tensor(masks[k][L], dtype=torch.long)
                        buf[k][tn] = t[sel].contiguous()
                else:
                    for k in (192, 128):
                        buf[k][tn] = t

            # Load full 512-expert layer tensors ONCE
            gu_512 = load_src_tensor(SRC_DIR, weight_map, hdr_cache, f"{pref}mlp.experts.gate_up_proj")
            dn_512 = load_src_tensor(SRC_DIR, weight_map, hdr_cache, f"{pref}mlp.experts.down_proj")

            for k in (192, 128):
                sel = masks[k][L]
                imp_gate = torch.from_numpy(imxs[k][L]["gate"]).to(dev)
                imp_up = torch.from_numpy(imxs[k][L]["up"]).to(dev)
                imp_dn = torch.from_numpy(imxs[k][L]["down"]).to(dev)
                dst_dict = buf[k]

                for new_e, orig_e in enumerate(sel):
                    ep = f"{pref}mlp.experts.{new_e}"
                    w_gate = gu_512[orig_e, :640, :].to(dev)
                    w_up = gu_512[orig_e, 640:, :].to(dev)
                    w_dn = dn_512[orig_e].to(dev)

                    if fmt == "nvfp4":
                        gu_amax = max(float(w_gate.float().abs().max().item()), float(w_up.float().abs().max().item()))
                        gu_s2 = max(gu_amax / (FP4_MAX * FP8_E4M3_MAX), 1e-12)
                        gw, gs, gs2 = quantize_nvfp4_block16_gpu(w_gate, scale2=gu_s2, imp=imp_gate[new_e], search_steps=16)
                        uw, us, us2 = quantize_nvfp4_block16_gpu(w_up, scale2=gu_s2, imp=imp_up[new_e], search_steps=16)
                        dw, ds, ds2 = quantize_nvfp4_block16_gpu(w_dn, scale2=None, imp=imp_dn[new_e], search_steps=16)
                        for pname, pw, ps, ps2 in [
                            ("gate_proj", gw, gs, gs2),
                            ("up_proj", uw, us, us2),
                            ("down_proj", dw, ds, ds2),
                        ]:
                            dst_dict[f"{ep}.{pname}.weight"] = pw.cpu()
                            dst_dict[f"{ep}.{pname}.weight_scale"] = ps.cpu()
                            dst_dict[f"{ep}.{pname}.weight_scale_2"] = ps2.cpu()
                            dst_dict[f"{ep}.{pname}.input_scale"] = one_f32
                    else:
                        for pname, wt, imp_e in [
                            ("gate_proj", w_gate, imp_gate[new_e]),
                            ("up_proj", w_up, imp_up[new_e]),
                            ("down_proj", w_dn, imp_dn[new_e]),
                        ]:
                            wp, wsc, wsh = quantize_w3a16_calibrated_gpu(wt, imp_e, group_size=64, search_steps=48)
                            dst_dict[f"{ep}.{pname}.weight_packed"] = wp.cpu()
                            dst_dict[f"{ep}.{pname}.weight_scale"] = wsc.cpu()
                            dst_dict[f"{ep}.{pname}.weight_shape"] = wsh.cpu()

            del gu_512, dn_512
            torch.cuda.empty_cache()

        for k in (192, 128):
            nb, dig, keys = write_safetensors_sha256(out_dirs[k] / sname, buf[k])
            for tn in keys:
                state[k]["weight_map"][tn] = sname
            state[k]["total_size"] += nb
            state[k]["sha256"][sname] = dig
            buf[k].clear()
        del buf
        gc.collect()
        print(
            f"[{fmt}] Wrote {sname} (layers {l_start:02d}..{l_end - 1:02d}) | "
            f"elapsed={time.time() - t0:.1f}s"
        )

    # --- Shards 14..21: copy the 8 shared PLE NVFP4 shards ---
    for p_idx in range(NUM_PLE_OUT_SHARDS):
        src_ple_name = f"ple-{p_idx + 1:05d}-of-{NUM_PLE_OUT_SHARDS:05d}.safetensors"
        dst_ple_name = f"model-{14 + p_idx:05d}-of-{total_shards:05d}.safetensors"
        pinfo = ple_meta["shards"][src_ple_name]
        for k in (192, 128):
            dst_path = out_dirs[k] / dst_ple_name
            if not dst_path.exists() or dst_path.stat().st_size != pinfo["file_bytes"]:
                shutil.copy2(SHARED_PLE_DIR / src_ple_name, dst_path)
            for tn in pinfo["keys"]:
                state[k]["weight_map"][tn] = dst_ple_name
            state[k]["total_size"] += pinfo["tensor_bytes"]
            state[k]["sha256"][dst_ple_name] = pinfo["sha256"]
    print(f"[{fmt}] Copied 8 shared PLE NVFP4 shards to both k192 and k128 [{time.time() - t0:.1f}s]")

    # --- Write config.json, model.safetensors.index.json, tokenizer, sha256_manifest.json ---
    qcfg = make_quant_config(fmt)
    for k in (192, 128):
        d = out_dirs[k]
        cfg = json.loads(json.dumps(src_cfg))
        cfg["text_config"]["num_experts"] = k
        cfg["text_config"]["ple_embedding_dtype"] = "nvfp4"
        cfg["text_config"]["mtp_num_hidden_layers"] = 1
        cfg["quantization_config"] = qcfg
        (d / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        idx_obj = {
            "metadata": {"total_size": state[k]["total_size"]},
            "weight_map": dict(sorted(state[k]["weight_map"].items())),
        }
        (d / "model.safetensors.index.json").write_text(json.dumps(idx_obj, indent=2), encoding="utf-8")
        copy_tokenizer_files(SRC_DIR, d)

        # Include config & index hashes in sha256_manifest.json
        manifest = dict(state[k]["sha256"])
        for extra in ["config.json", "model.safetensors.index.json"]:
            manifest[extra] = sha256_file(d / extra)
        (d / "sha256_manifest.json").write_text(
            json.dumps(dict(sorted(manifest.items())), indent=2), encoding="utf-8"
        )
        print(
            f"[{fmt}] FINALIZED {d.name}: {len(state[k]['weight_map'])} tensors, "
            f"{state[k]['total_size'] / 1024**3:.3f} GiB tensor bytes"
        )


def main() -> None:
    set_working_set_limit(10)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["ple", "nvfp4", "w3a16", "all"])
    args = ap.parse_args()
    if args.stage in ("ple", "all"):
        stage_ple()
    if args.stage in ("nvfp4", "all"):
        build_pair_for_format("nvfp4")
    if args.stage in ("w3a16", "all"):
        build_pair_for_format("w3a16")


if __name__ == "__main__":
    main()
