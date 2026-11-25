#!/usr/bin/env python3
"""100% full-shard header, shape, total_size, SHA-256, and byte-level audit for
<release_safetensors_dir>/ deliverables.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from pathlib import Path

SRC_DIR = Path(os.environ.get("QWEN38_SRC_DIR", "./src_bf16"))
RELEASE_ROOT = Path(os.environ.get("QWEN38_RELEASE_DIR", "./release_safetensors"))

DTYPE_BYTES = {
    "BF16": 2, "F16": 2, "F32": 4, "F64": 8,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}


def read_st_header(path: Path):
    fsize = path.stat().st_size
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return fsize, hdr_len, hdr


def read_raw_tensor(path: Path, key: str) -> bytes:
    _, hdr_len, hdr = read_st_header(path)
    a, b = hdr[key]["data_offsets"]
    with path.open("rb") as f:
        f.seek(8 + hdr_len + a)
        return f.read(b - a)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def audit_target(name: str, k: int, fmt: str, src_wm: dict) -> dict:
    d = RELEASE_ROOT / name
    assert d.is_dir(), f"Missing dir: {d}"
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    assert tc["num_experts"] == k, f"{name}: num_experts={tc['num_experts']} != {k}"
    assert tc["ple_embedding_dtype"] == "nvfp4", f"{name}: ple_embedding_dtype != nvfp4"
    assert tc["mtp_num_hidden_layers"] == 1, f"{name}: mtp_num_hidden_layers != 1"
    qcfg = cfg["quantization_config"]
    if fmt == "nvfp4":
        assert qcfg["quant_method"] == "modelopt_fp4" and qcfg["quant_algo"] == "W4A16_NVFP4"
    else:
        assert qcfg["quant_method"] == "compressed-tensors"
        assert qcfg["config_groups"]["group_0"]["weights"]["num_bits"] == 3

    idx = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    mtp_leaks = [t for t in wm if t.startswith("mtp.")]
    assert not mtp_leaks, f"{name}: leaked mtp tensors: {mtp_leaks[:5]}"

    manifest = json.loads((d / "sha256_manifest.json").read_text(encoding="utf-8"))
    shards = sorted(set(wm.values()))
    seen_keys = set()
    total_tensor_bytes = 0
    total_file_bytes = 0

    # Verify every shard header, offsets, shapes, dtypes, and SHA-256
    for sfn in shards:
        sp = d / sfn
        assert sp.exists(), f"{name}: missing shard {sfn}"
        fsize, hdr_len, hdr = read_st_header(sp)
        total_file_bytes += fsize
        data_region = fsize - 8 - hdr_len
        spans = []
        for tn, info in hdr.items():
            if tn == "__metadata__":
                continue
            assert wm.get(tn) == sfn, f"{name}: {tn} weight_map mismatch"
            seen_keys.add(tn)
            a, b = info["data_offsets"]
            numel = 1
            for dim in info["shape"]:
                numel *= dim
            exp_bytes = numel * DTYPE_BYTES[info["dtype"]]
            assert b - a == exp_bytes, f"{name}: {tn} byte mismatch {b - a} != {exp_bytes}"
            spans.append((a, b))
            total_tensor_bytes += exp_bytes

        spans.sort()
        assert spans and spans[0][0] == 0 and spans[-1][1] == data_region, f"{name}: {sfn} offset gap/overflow"
        for i in range(1, len(spans)):
            assert spans[i][0] == spans[i - 1][1], f"{name}: {sfn} non-contiguous span at {i}"

        actual_sha = sha256_file(sp)
        assert manifest.get(sfn) == actual_sha, f"{name}: SHA-256 mismatch on {sfn}"

    assert seen_keys == set(wm.keys()), f"{name}: index/header key set mismatch"
    assert idx["metadata"]["total_size"] == total_tensor_bytes, (
        f"{name}: total_size {idx['metadata']['total_size']} != {total_tensor_bytes}"
    )

    # Check router, expert counts, and PLE shards
    for L in range(48):
        gk = f"model.language_model.layers.{L}.mlp.gate.weight"
        _, _, hdr = read_st_header(d / wm[gk])
        assert hdr[gk]["shape"] == [k, 2560] and hdr[gk]["dtype"] == "BF16", f"{name}: bad gate {gk}"
        # Spot check first and last expert shapes
        for e in (0, k - 1):
            ep = f"model.language_model.layers.{L}.mlp.experts.{e}"
            if fmt == "nvfp4":
                assert f"{ep}.gate_proj.weight" in wm and f"{ep}.down_proj.weight_scale_2" in wm
                _, _, eh = read_st_header(d / wm[f"{ep}.gate_proj.weight"])
                assert eh[f"{ep}.gate_proj.weight"]["shape"] == [640, 1280]
                assert eh[f"{ep}.gate_proj.weight"]["dtype"] == "U8"
                assert eh[f"{ep}.gate_proj.weight_scale"]["shape"] == [640, 160]
                assert eh[f"{ep}.gate_proj.weight_scale"]["dtype"] == "F8_E4M3"
                assert eh[f"{ep}.down_proj.weight"]["shape"] == [2560, 320]
                # Verify gate/up share identical weight_scale_2
                g_s2 = read_raw_tensor(d / wm[f"{ep}.gate_proj.weight_scale_2"], f"{ep}.gate_proj.weight_scale_2")
                u_s2 = read_raw_tensor(d / wm[f"{ep}.up_proj.weight_scale_2"], f"{ep}.up_proj.weight_scale_2")
                assert g_s2 == u_s2, f"{name}: L{L} E{e} gate/up weight_scale_2 mismatch!"
            else:
                assert f"{ep}.gate_proj.weight_packed" in wm and f"{ep}.down_proj.weight_shape" in wm
                _, _, eh = read_st_header(d / wm[f"{ep}.gate_proj.weight_packed"])
                assert eh[f"{ep}.gate_proj.weight_packed"]["shape"] == [640, 240]
                assert eh[f"{ep}.gate_proj.weight_packed"]["dtype"] == "I32"
                assert eh[f"{ep}.gate_proj.weight_scale"]["shape"] == [640, 40]
                assert eh[f"{ep}.gate_proj.weight_scale"]["dtype"] == "BF16"
                assert eh[f"{ep}.down_proj.weight_packed"]["shape"] == [2560, 60]

    ple_pref = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    assert f"{ple_pref}.weight_scale_2" in wm
    for i in range(128):
        assert f"{ple_pref}.shard_{i}.weight" in wm and f"{ple_pref}.shard_{i}.weight_scale" in wm

    # Byte-exact spot-check of untouched sensitive BF16 tensors against <src_bf16_dir>
    spot_keys = [
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.47.mlp.shared_expert.down_proj.weight",
        "model.visual.patch_embed.proj.weight",
    ]
    for sk in spot_keys:
        b_dst = read_raw_tensor(d / wm[sk], sk)
        b_src = read_raw_tensor(SRC_DIR / src_wm[sk], sk)
        assert b_dst == b_src, f"{name}: byte mismatch on sensitive tensor {sk}"

    # Verify config.json & index.json SHA-256
    for extra in ["config.json", "model.safetensors.index.json"]:
        assert manifest.get(extra) == sha256_file(d / extra), f"{name}: SHA-256 mismatch on {extra}"

    return {
        "name": name,
        "k": k,
        "format": fmt,
        "shards": len(shards),
        "tensors": len(wm),
        "tensor_gib": round(total_tensor_bytes / 1024**3, 3),
        "disk_gib": round(total_file_bytes / 1024**3, 3),
        "status": "PASS",
    }


def audit_mtp(src_wm: dict) -> dict:
    d = RELEASE_ROOT / "qwen38-mtp512-bf16"
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "qwen4_exp"
    assert cfg["text_config"]["num_experts"] == 512
    assert cfg["text_config"]["mtp_num_hidden_layers"] == 1
    assert "vision_config" in cfg

    idx = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    assert len(wm) == 33, f"Expected 33 tensors in MTP, got {len(wm)}"

    # Rebuild/refresh sha256_manifest.json if needed, then verify byte-exact vs <src_bf16_dir>
    total_tensor_bytes = 0
    total_file_bytes = 0
    shards = sorted(set(wm.values()))
    manifest = {}
    for sfn in shards:
        sp = d / sfn
        fsize, hdr_len, hdr = read_st_header(sp)
        total_file_bytes += fsize
        for tn, info in hdr.items():
            if tn == "__metadata__":
                continue
            a, b = info["data_offsets"]
            total_tensor_bytes += b - a
            # Byte-exact check vs <src_bf16_dir>
            assert read_raw_tensor(sp, tn) == read_raw_tensor(SRC_DIR / src_wm[tn], tn), f"MTP mismatch: {tn}"
        manifest[sfn] = sha256_file(sp)
    assert idx["metadata"]["total_size"] == total_tensor_bytes
    for extra in ["config.json", "model.safetensors.index.json"]:
        manifest[extra] = sha256_file(d / extra)
    (d / "sha256_manifest.json").write_text(json.dumps(dict(sorted(manifest.items())), indent=2), encoding="utf-8")

    return {
        "name": "qwen38-mtp512-bf16",
        "k": 512,
        "format": "bf16",
        "shards": len(shards),
        "tensors": len(wm),
        "tensor_gib": round(total_tensor_bytes / 1024**3, 3),
        "disk_gib": round(total_file_bytes / 1024**3, 3),
        "status": "PASS",
    }


def main() -> None:
    src_wm = json.loads((SRC_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    results = []
    results.append(audit_mtp(src_wm))
    for name, k, fmt in [
        ("qwen38-k192_v3-nvfp4", 192, "nvfp4"),
        ("qwen38-k128_v3-nvfp4", 128, "nvfp4"),
        ("qwen38-k192_v3-w3a16", 192, "w3a16"),
        ("qwen38-k128_v3-w3a16", 128, "w3a16"),
    ]:
        results.append(audit_target(name, k, fmt, src_wm))
    print(json.dumps(results, indent=2))
    print("ALL_5_SAFETENSORS_DELIVERABLES_AUDIT_PASS")


if __name__ == "__main__":
    main()
