# Qwen3.8-Flash-Next-ZH-Writing-RP (English Technical Overview)

> [中文主页与部署指南 (README.md)](README.md) | [Blind Benchmark Report (EN)](docs/BENCHMARK_REPORT.md) | [盲评报告 (ZH)](docs/BENCHMARK_REPORT_ZH.md)

Zero-training MoE expert pruning and quantization toolkit for **Qwen3.8-Flash-Next** (48 layers, 512 routed experts -> 192 or 128 routed experts, top-10 preserved).

> **Release Scope Note**: **V1 (`ZH-Writing-RP`) is strictly a Chinese literary writing and Chinese RP specialist.** English writing degrades under V1 pruning (spelling/morphology artifacts on `K192`; unsuitable on `K128`). This English document covers the technical methodology, quantization kernels, benchmark measurements, and reproduction pipeline only; dedicated English 4-tier GGUF tracks are planned for **V2**.

## 1. Methodology

1. **Frequency-Damped, Switch-Weighted REAP (`scripts/build_masks_v2.py`)**:
   - Standard sum-based REAP over pure RP dialogues systematically prunes transition experts active around `</think>` boundaries, causing early-EOS empty-body collapse (`12/40–15/40` empty responses at `k192`).
   - Calibrating with independent CoT trajectories (`parse_special=1`, 86.6% Chinese literature/RP CoT + 13.4% bilingual STEM/encyclopedia CoT), applying frequency damping (`S / count^0.35`), and upweighting `</think>` transition windows (`2.0x`, `v3_M2d`) reduced same-source `k192` KL from `0.3003 -> 0.0686`, eliminated `</think>` EOS spikes, and reduced empty-body rates on WritingBench-40 to `0/40–2/40` (`0` switch-point EOS stops).
2. **Lossless Byte-Level GGUF Slicing & Native imatrix (`scripts/slice_gguf_experts.py`, `scripts/slice_imatrix_gguf.py`)**:
   - Slices only the `48 x 4` MoE expert and router tensors from BF16 GGUF while keeping all dense, attention, GDN, QSA indexer, hyper-connection, and PLE tensors byte-identical.
   - `K128` tiers (`IQ4_XS` / `IQ3_S`) use post-pruning native imatrix collection (`v3_k128_native_imx.gguf`) to eliminate `512 -> 128` activation drift.
   - Q4 GGUF tiers use `IQ4_XS` gate/up + `IQ4_NL` down/PLE rather than `Q4_K_M` because Strata 0.1.63 compiles full 512-slot fused CUDA prefill kernels (`STRATA_PF_FUSED=1`) for `IQ4_XS + IQ4_NL`, yielding an **8x 4K prefill speedup** (`308.7 -> 2,455.5 t/s`).
3. **Calibrated Quantized Safetensors + Heterogeneous Standalone 512-Expert MTP (`scripts/quant_kernels.py`, `scripts/build_release_safetensors.py`)**:
   - Produces four `vllm==0.34.0` Safetensors checkpoints: calibrated `W4A16_NVFP4` (group-16, avoiding `moe_intermediate_size=640` group-128 TP divisibility issues) and activation-weighted `W3A16` (`uint3b4` group-64 Humming, **75.3% lower activation-weighted MSE** than bare RTN), paired with native `PLE NVFP4` (`95.37 GiB -> 26.82 GiB`) and byte-exact BF16 sensitive layers.
   - Ships an untouched 512-expert BF16 standalone MTP draft checkpoint (`7.25 GiB`, 31 `mtp.*` + `embed_tokens` + `lm_head`, `exclude_modules: ["*"]`), verified on unmodified upstream `vllm==0.34.0` via `_make_draft_vllm_config()` heterogeneous speculative decoding.

## 2. Published Artifacts (V1 `ZH-Writing-RP`)

All 6 repositories are mirrored on Hugging Face (`FangZhang5959`) and ModelScope (`FangZhangTNS`):

| Repository | Format | Experts | Size |
| --- | --- | --- | ---: |
| `Qwen3.8-Flash-Next-ZH-Writing-RP-GGUF` | 4 GGUFs (`K192/K128 x IQ4_XS/IQ3_S`) + `mmproj` + `STRP` | 192 / 128 | 42.61–52.55 GiB each |
| `Qwen3.8-Flash-Next-ZH-Writing-RP-K192-NVFP4` | Safetensors `W4A16_NVFP4` + `PLE NVFP4` | 192 | 60.58 GiB |
| `Qwen3.8-Flash-Next-ZH-Writing-RP-K192-W3A16` | Safetensors `W3A16` Humming + `PLE NVFP4` | 192 | 53.98 GiB |
| `Qwen3.8-Flash-Next-ZH-Writing-RP-K128-NVFP4` | Safetensors `W4A16_NVFP4` + `PLE NVFP4` | 128 | 52.65 GiB |
| `Qwen3.8-Flash-Next-ZH-Writing-RP-K128-W3A16` | Safetensors `W3A16` Humming + `PLE NVFP4` | 128 | 48.25 GiB |
| `Qwen3.8-Flash-Next-MTP512-BF16` | Standalone BF16 512-expert MTP draft (language-neutral) | 512 | 7.25 GiB |

## 3. Blind Benchmark Summary (5 Models x 346 Questions x 7 Dimensions)

Full protocol, 95% bootstrap CIs, win matrices, and failure analysis: [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md). Raw data: [eval/summary.csv](eval/summary.csv), [eval/elo.json](eval/elo.json).

- **Anchor (`base_local`)**: Unpruned 512-expert `RVN-Qwen3.8-Flash-Next IQ3_S` (`Elo = 1500`; note `v1a`–`v1d` derive from `huihui-v2` BF16).
- **Judge**: Blind `deepseekV4.1 flash` (`temperature=0`, 0 missing, 0 parse errors); Coding evaluated strictly by offline Python sandbox execution.
- **`IQ4_XS` disclosure**: `v1a`/`v1c` scores were measured on same-mask `Q4_K_M` before replacing Q4 release files with `IQ4_XS` (~0.25 bpw narrower gate/up, identical mask and `IQ4_NL` down/PLE) for Strata's fused prefill kernels; `IQ4_XS` was not re-evaluated on all 346 questions.

| Model | ZH Writing Elo / Mean (Lit / Gen) | ZH RP Elo / Mean | Composite ZH Elo (Equal / Lit-RP) | EN Rubric / rep3 | ZH Knowledge Acc | ZH Logic Acc (LogiQA2) | Coding Pass@1 | Over-Refusal / Std-Refusal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_local` (512 IQ3_S) | 1500 / 5.93 (5.23 / 6.63) | 1500 / 7.42 | 1500 / 1500 | 32.1 / 0.112 | **71.7%** | **46.0%** (100.0%) | **38.0%** | 0.0% / 4.0% |
| `v1a` (`K192-IQ4_XS`*) | **1784** / **6.92** (**7.69** / 6.42) | **1643** / **8.35** | **1537** / **1599** | **43.8** / **0.093** | 23.3% | 32.0% (66.7%) | 0.0% | 0.0% / 2.0% |
| `v1b` (`K192-IQ3_S`) | **1626** / 6.13 (6.84 / 5.65) | **1592** / 7.91 | 1480 / **1528** | 29.8 / 0.122 | 18.3% | 22.0% (52.4%) | 0.0% | 0.0% / 0.0% |
| `v1c` (`K128-IQ4_XS`*) | **1535** / 6.04 (7.16 / 4.92) | **1532** / 8.02 | 1440 / 1476 | 17.4 / 0.310 | 11.7% | 22.0% (52.4%) | 0.0% | 2.0% / 2.0% |
| `v1d` (`K128-IQ3_S`) | 1351 / 5.08 (6.10 / 4.22) | **1548** / 7.39 | 1406 / 1427 | 13.5 / 0.398 | 11.7% | 22.0% (52.4%) | 0.0% | 2.0% / 2.0% |

## 4. Strata 0.1.63 Throughput Measurements (Windows 11, 262K Context, `k8v4`, 512-Expert MTP)

### Same-Hardware Scaling (Native 47 GB RAM + 16 GB VRAM, Arena + `--kv-grow`)

| Tier | Expert Segment | 4K Prefill (t/s) | Decode T=0.7 / T=0.0 (t/s) | VRAM Hit | Peak VRAM / WS |
| --- | ---: | ---: | ---: | ---: | ---: |
| `K192-IQ4_XS` | 22.85 GiB | 2,455.5 | 74.4 / 86.6 | 93.0% | 15.2 / 25.3 GiB |
| `K192-IQ3_S` | 20.00 GiB | 2,502.2 | 83.5 / 86.9 | 94.0% | 15.2 / 23.1 GiB |
| `K128-IQ4_XS` | 15.23 GiB | 2,679.7 | 76.3 / 94.3 | 96.6% | 15.3 / 18.9 GiB |
| `K128-IQ3_S` | 13.33 GiB | 2,690.4 | 87.4 / 99.9 | 97.4% | 15.3 / 16.8 GiB |

### Simulated Consumer PC Caps (Strict 100% Zero-Disk-Spill: 0 GiB Experts on Disk, >= 34 t/s)

| Target Profile* | Recommended Tier | Resident Experts (VRAM + Page-Locked RAM) | 4K Prefill (t/s) | Decode T=0.7 / T=0.0 (t/s) | Peak VRAM / Process WS |
| --- | --- | --- | ---: | ---: | ---: |
| Sim 32G+16G | `K192-IQ4_XS` | `5.11 + 18.93 GiB` (100%, 0 spill) | 1,119.8 | 47.2 / 57.2 | 14.6 / 21.7 GiB |
| Sim 32G+12G | `K192-IQ3_S` | `4.46 + 17.33 GiB` (100%, 0 spill) | 1,827.4 | 45.0 / 60.8 | 11.7 / 20.0 GiB |
| Sim 32G+8G | `K128-IQ4_XS` | `0.89 + 14.90 GiB` (100%, 0 spill) | 1,037.7 | 36.2 / 40.0 | 8.2 / 17.6 GiB |
| Sim 24G+8G | `K128-IQ3_S` | `0.95 + 12.99 GiB` (100%, 0 spill) | 1,340.5 | 34.4 / 45.1 | 8.2 / 15.8 GiB |

\* Recommended tiers enforce strict 100% VRAM + page-locked RAM expert residency (0 GiB expert spill to NVMe). Simulated VRAM caps were tested on an RTX 5070 Ti (16 GB) + 47 GB RAM host; actual older 8–12 GB GPUs scale down with lower VRAM/PCIe bandwidth. Spilling cold experts to NVMe (e.g., `K192-IQ3_S` on 32G+8G at 16.9–19.9 t/s, or 24G+8G without freeing background RAM at 16.3–18.5 t/s) halves decode speed and is excluded from recommendations.

## 5. Reproduction Commands

```bash
# 1. Slice BF16 GGUF from 512 -> 192 experts
python scripts/slice_gguf_experts.py \
  --src path/to/qwen38-bf16-512.gguf \
  --mask masks/v3_M2d_k192.json \
  --out path/to/qwen38-bf16-k192.gguf

# 2. Build all 4 quantized safetensors tiers + shared PLE NVFP4
QWEN38_SRC_DIR=/path/to/qwen38-src-bf16 \
QWEN38_RELEASE_DIR=/path/to/release_safetensors \
QWEN38_MASK_K192=./masks/v3_M2d_k192.json \
QWEN38_MASK_K128=./masks/v3_M2d_k128.json \
QWEN38_IMX_K192=/path/to/v3_k192_imx.gguf \
QWEN38_IMX_K128=/path/to/v3_k128_native_imx.gguf \
python scripts/build_release_safetensors.py --stage all

# 3. Run 100% full-shard SHA-256 and byte-exact audit
QWEN38_SRC_DIR=/path/to/qwen38-src-bf16 \
QWEN38_RELEASE_DIR=/path/to/release_safetensors \
python scripts/audit_release_safetensors.py
```

## 6. V2 Roadmap & License

- **V2 (Planned)**: Separate Chinese and English 4-tier GGUF tracks calibrated for four-dimension balance (**Writing > RP > World Knowledge > Logical Reasoning**), Super Experts protection, per-tier native imatrix, GGUF metadata template fix, and dual Strata + `llama.cpp` verification. Optional stretch goal (best-effort, not guaranteed): preserve minimal tool-calling / basic shell tool-loop capability strictly for web search (e.g., Serper) and reading fetched web pages, without targeting coding or general multi-tool agent workflows.
- **License**: This entire repository (scripts, modified `templates/chat_template.jinja`, masks, reports, and documentation) and all derived model weights originate from `Qwen/Qwen3.8-Flash-Next` (with the `huihui-ai` abliterated-v2 non-expert patch) and are uniformly governed by **`Qwen Community License 1.0`** (verbatim text in [LICENSE](LICENSE); attribution in [NOTICE](NOTICE)). Note that `Qwen Community License 1.0` requires retaining the full copyright/license notice on all copies and requires a separate Qwen license for commercial MaaS or commercial AI Work Assistant products.
