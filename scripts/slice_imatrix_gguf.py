#!/usr/bin/env python3
"""Slice a 512-expert llama.cpp imatrix GGUF to match a pruned k-expert mask.

In llama.cpp's GGUF imatrix format, routed MoE tensors store per-expert statistics along
the outermost axis (dim1 = 512):
  blk.{L}.ffn_{gate,up,down}_exps.weight.in_sum2  [H, 512] F32 -> [H, k] F32
  blk.{L}.ffn_{gate,up,down}_exps.weight.counts   [1, 512] F32 -> [1, k] F32
All other tensors (including ffn_gate_inp, dense attention, shared experts, output) keep
their exact shapes and bytes untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

_strata_candidates = [
    Path(os.environ.get("STRATA_TOOLS_DIR", "strata_tools")),
    Path.cwd() / "strata_tools",
]
for _cand in _strata_candidates:
    if (_cand / "gguf_reader.py").exists():
        sys.path.insert(0, str(_cand))
        break
import gguf_reader

GGUF_MAGIC = 0x46554747
IMX_MOE_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_exps|ffn_up_exps|ffn_down_exps)\.weight\.(in_sum2|counts)$")


def align_up(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) // alignment * alignment


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def read_raw_gguf(path: Path):
    with path.open("rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
        assert magic == GGUF_MAGIC and version == 3

        def read_str_raw():
            nb = f.read(8)
            (n,) = struct.unpack("<Q", nb)
            sb = f.read(n)
            return sb.decode("utf-8", "replace"), nb + sb

        def read_val_raw(vtype: int):
            name, sz = gguf_reader.GGUF_META[vtype]
            if name == "string":
                _, raw = read_str_raw()
                return raw
            if name == "array":
                hdr = f.read(12)
                et, count = struct.unpack("<IQ", hdr)
                ename, esz = gguf_reader.GGUF_META[et]
                if ename == "string":
                    parts = [hdr]
                    for _ in range(count):
                        _, sraw = read_str_raw()
                        parts.append(sraw)
                    return b"".join(parts)
                return hdr + f.read(count * esz)
            return f.read(sz)

        kvs = []
        alignment = 32
        for _ in range(n_kv):
            key, key_raw = read_str_raw()
            vtype_raw = f.read(4)
            (vtype,) = struct.unpack("<I", vtype_raw)
            val_raw = read_val_raw(vtype)
            if key == "general.alignment":
                alignment = struct.unpack("<I", val_raw)[0]
            kvs.append((key, key_raw, vtype_raw, val_raw))

        tensors = []
        for _ in range(n_tensors):
            name, _ = read_str_raw()
            (n_dims,) = struct.unpack("<I", f.read(4))
            shape = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            type_id, offset = struct.unpack("<IQ", f.read(12))
            type_name = gguf_reader.GGML_TYPES.get(type_id, f"type{type_id}")
            tensors.append(gguf_reader.TensorInfo(name, shape, type_id, type_name, offset))

        data_start = align_up(f.tell(), alignment)
    return version, alignment, kvs, tensors, data_start


def slice_imatrix(src: Path, indices_path: Path, dst: Path):
    idx_data = json.loads(indices_path.read_text(encoding="utf-8"))["layers"]
    keep_layers = {int(il): sorted(int(x) for x in ids) for il, ids in idx_data.items()}
    k = len(keep_layers[0])
    assert len(keep_layers) == 48 and all(len(v) == k for v in keep_layers.values())

    version, alignment, kvs, tensors, src_data_start = read_raw_gguf(src)

    new_tensors = []
    cur_off = 0
    sliced = 0
    for t in tensors:
        nbytes = t.expected_bytes()
        assert nbytes is not None
        m = IMX_MOE_RE.match(t.name)
        if m:
            il = int(m.group(1))
            assert t.shape[-1] == 512 and nbytes % 512 == 0, f"Unexpected shape {t.name}: {t.shape}"
            per_exp = nbytes // 512
            new_shape = list(t.shape[:-1]) + [k]
            new_nbytes = per_exp * k
            sliced += 1
            new_tensors.append((t, new_shape, cur_off, new_nbytes, il, per_exp))
        else:
            new_tensors.append((t, list(t.shape), cur_off, nbytes, None, 0))
            new_nbytes = nbytes
        cur_off = align_up(cur_off + new_nbytes, alignment)

    assert sliced == 48 * 3 * 2, f"Expected 288 sliced imatrix tensors, got {sliced}"

    hdr = bytearray()
    hdr += struct.pack("<IIQQ", GGUF_MAGIC, version, len(new_tensors), len(kvs))
    for _, key_raw, vtype_raw, val_raw in kvs:
        hdr += key_raw + vtype_raw + val_raw
    for t, new_shape, new_off, _, _, _ in new_tensors:
        hdr += pack_str(t.name)
        hdr += struct.pack("<I", len(new_shape))
        hdr += struct.pack(f"<{len(new_shape)}Q", *new_shape)
        hdr += struct.pack("<IQ", t.type_id, new_off)

    dst_data_start = align_up(len(hdr), alignment)
    total_size = dst_data_start + cur_off
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fin, dst.open("wb") as fout:
        fout.write(hdr)
        if dst_data_start > len(hdr):
            fout.write(b"\x00" * (dst_data_start - len(hdr)))
        for t, _, new_off, new_nbytes, il, per_exp in new_tensors:
            pos = dst_data_start + new_off
            if pos > fout.tell():
                fout.write(b"\x00" * (pos - fout.tell()))
            src_base = src_data_start + t.offset
            if il is None:
                fin.seek(src_base)
                fout.write(fin.read(new_nbytes))
            else:
                for eid in keep_layers[il]:
                    fin.seek(src_base + eid * per_exp)
                    fout.write(fin.read(per_exp))
        if fout.tell() < total_size:
            fout.write(b"\x00" * (total_size - fout.tell()))

    g_out = gguf_reader.GGUFFile(dst)
    assert len(g_out.tensors) == len(tensors)
    assert os.path.getsize(dst) == total_size
    print(f"VERIFIED imatrix slice: {dst} ({total_size/(1024**2):.1f} MiB, k={k}, sliced={sliced})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--indices", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    slice_imatrix(Path(args.src), Path(args.indices), Path(args.dst))


if __name__ == "__main__":
    main()
