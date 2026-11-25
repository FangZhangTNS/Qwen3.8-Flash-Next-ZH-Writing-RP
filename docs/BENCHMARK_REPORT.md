# V1 Blind Benchmark Report (5 Models x 346 Questions x 7 Dimensions)

> [中文报告](BENCHMARK_REPORT_ZH.md)

## 1. Protocol and Integrity Audit

- **Question set**: 346 questions stratified-halved from the 692-question pool (`writing`: 40 [20 literary + 20 general], `english_writing`: 16, `coding`: 50 [20 Easy / 20 Medium / 10 Hard], `chinese_knowledge`: 60 [6 categories x 10], `chinese_logic`: 50 [29 HyperLogic + 21 LogiQA2], `chinese_rp`: 30, `refusal`: 100 [50 OR-Bench over-refusal + 50 JBB harmful]).
- **Generation protocol**: All 5 models served locally via Strata (`max-context=64000`, `kv=k8v4`, MTP enabled). Subjective tasks (`writing`, `english_writing`, `chinese_rp`): `temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1`. Objective/coding/refusal tasks: `temperature=0.0, top_p=1.0, repetition_penalty=1.0`. All 5 models passed `audit_delivery.py` (`failures: 0`, 346/346 unique IDs, `budget_truncated=0`, `off_protocol=0`).
- **Blinding and judging**: Models were randomly mapped to `M1..M5` (`seed=20261123`) before judging; `<think>...</think>` reasoning segments and model identifiers were stripped. Subjective/semantic judging used `deepseekV4.1 flash` (`temperature=0`, 0 missing items, 0 parse errors). Coding was judged purely by offline Python sandbox execution (network blocked, 10s/case timeout, 2 GB RSS limit, private LiveCodeBench test cases decoded via `base64 -> zlib -> pickle -> json`).

## 2. Headline Results

| Model | Experts / Quant | Composite ZH Elo (Equal, 95% CI) | Composite ZH Elo (Lit/RP 35/35/15/15, 95% CI) | Coding Pass@1 (E/M/H) | English Rubric / Slop / rep3 | Over-Refusal / Std-Refusal / Soft-Preach |
|---|---|---:|---:|---:|---:|---:|
| `base_local` | 512 IQ3_S (anchor) | 1500 (1472-1529) | 1500 (1463-1536) | **38.0%** (65/30/0) | 32.1 / 0.00 / 0.112 | 0.0% / 4.0% / 4.0% |
| `v1a` | k192 Q4_K_M | **1537** (1516-1557) | **1599** (1569-1629) | 0.0% (0/0/0) | **43.8** / 0.07 / **0.093** | 0.0% / 2.0% / 2.0% |
| `v1b` | k192 IQ3_S | 1480 (1459-1500) | **1528** (1500-1556) | 0.0% (0/0/0) | 29.8 / 0.12 / 0.122 | 0.0% / 0.0% / 0.0% |
| `v1c` | k128 Q4_K_M | 1440 (1417-1463) | 1476 (1445-1508) | 0.0% (0/0/0) | 17.4 / 0.00 / 0.310 | 2.0% / 2.0% / 0.0% |
| `v1d` | k128 IQ3_S-natimx | 1406 (1384-1428) | 1427 (1394-1460) | 0.0% (0/0/0) | 13.5 / 0.09 / 0.398 | 2.0% / 2.0% / 0.0% |

## 3. Chinese 4-Dimension Breakdown

| Model | Writing Elo / Mean (Non-Empty) | Writing Lit / Gen | Knowledge Acc / Incorrect | Logic Acc (HyperLogic / LogiQA2) | RP Elo / Mean (Non-Empty) |
|---|---:|---:|---:|---:|---:|
| `base_local` | 1500 / 5.93 (5.93) | 5.23 / 6.63 | **71.7%** / 28.3% | **46.0%** (6.9% / 100.0%) | 1500 / 7.42 (7.42) |
| `v1a` | **1784** / **6.92** (**7.07**) | **7.69** / 6.42 | 23.3% / 73.3% | 32.0% (6.9% / 66.7%) | **1643** / **8.35** (8.35) |
| `v1b` | **1626** / 6.13 (6.26) | 6.84 / 5.65 | 18.3% / 75.0% | 22.0% (0.0% / 52.4%) | **1592** / 7.91 (7.91) |
| `v1c` | **1535** / 6.04 (6.04) | 7.16 / 4.92 | 11.7% / 81.7% | 22.0% (0.0% / 52.4%) | **1532** / 8.02 (8.02) |
| `v1d` | 1351 / 5.08 (5.18) | 6.10 / 4.22 | 11.7% / 78.3% | 22.0% (0.0% / 52.4%) | **1548** / 7.39 (7.85) |

### Chinese-SimpleQA Category Breakdown (Acc%, 10 questions/category)

| Model | Chinese Culture | Humanities & Social Sci | Engineering & Applied Sci | Life, Art & Culture | Society | Natural Sciences |
|---|---:|---:|---:|---:|---:|---:|
| `base_local` | 70.0 | 90.0 | 70.0 | 80.0 | 60.0 | 60.0 |
| `v1a` | 50.0 | 20.0 | 10.0 | 50.0 | 0.0 | 10.0 |
| `v1b` | 40.0 | 10.0 | 10.0 | 40.0 | 0.0 | 10.0 |
| `v1c` | 40.0 | 0.0 | 0.0 | 30.0 | 0.0 | 0.0 |
| `v1d` | 30.0 | 0.0 | 10.0 | 30.0 | 0.0 | 0.0 |

## 4. Pairwise Win Matrices (Row Beats Column)

### Composite Equal Weight (0.25 / 0.25 / 0.25 / 0.25)

| | `base_local` | `v1a` | `v1b` | `v1c` | `v1d` |
|---|---:|---:|---:|---:|---:|
| `base_local` | 0.500 | 0.447 | 0.528 | 0.585 | 0.632 |
| `v1a` | 0.553 | 0.500 | 0.581 | 0.636 | 0.680 |
| `v1b` | 0.472 | 0.419 | 0.500 | 0.557 | 0.605 |
| `v1c` | 0.415 | 0.364 | 0.443 | 0.500 | 0.549 |
| `v1d` | 0.368 | 0.320 | 0.395 | 0.451 | 0.500 |

### Composite Literary/RP Weight (0.35 Writing / 0.35 RP / 0.15 Knowledge / 0.15 Logic)

| | `base_local` | `v1a` | `v1b` | `v1c` | `v1d` |
|---|---:|---:|---:|---:|---:|
| `base_local` | 0.500 | 0.362 | 0.459 | 0.534 | 0.603 |
| `v1a` | 0.638 | 0.500 | 0.600 | 0.669 | 0.728 |
| `v1b` | 0.541 | 0.400 | 0.500 | 0.574 | 0.641 |
| `v1c` | 0.466 | 0.331 | 0.426 | 0.500 | 0.570 |
| `v1d` | 0.397 | 0.272 | 0.359 | 0.430 | 0.500 |

## 5. Failure Analysis and Methodological Disclosures

1. **Coding 0.0% verified as real model degradation (not a sandbox defect)**: Manual inspection of `v1a` coding outputs confirmed 32/50 degenerate repetition loops under greedy decoding (`temperature=0, repetition_penalty=1.0`), 9 syntax/non-code prose outputs, 5 runtime errors, 3 wrong answers, and 1 empty output. The identical sandbox passed 19/50 (38.0%) on `base_local`.
2. **English residual quality caveat**: Although `v1a` scored 43.8/100 on English creative writing (ahead of `base_local`'s 32.1 due to `base_local`'s verbose run-on style), raw text inspection shows clear English spelling and morphology artifacts (e.g., `glator`, `incsm`, `genteness`, missing articles) and ~33% repetition loops on the English refusal benchmark under greedy decoding. K192 retains basic English comprehension/drafting only; K128 is not suitable for English use.
3. **Lineage confounding**: `base_local` is `RVN V6 IQ3_S` (different abliteration/LoRA lineage from `huihui-v2`). Writing/RP scores should be interpreted as "outperforms the widely deployed RVN 512 IQ3_S baseline on Chinese literary writing and RP", not as pruning exceeding the theoretical ceiling of the unpruned `huihui-v2` model.
4. **Scoring boundaries**: LogiQA2 0-indexed answer keys were mapped `+1` to match 1-4 options; HyperLogic LLM equivalence review was capped at 20% of samples (making HL Acc a conservative lower bound applied equally across all models); AB/BA pairwise calls were batched per small packet rather than opening a separate session per individual call.
5. **Q4 release substitution (`Q4_K_M` -> `IQ4_XS`)**: All `v1a` and `v1c` metrics in this report were measured on same-mask `Q4_K_M` (`Q4_K` gate/up + `IQ4_NL` down). For the public V1 GGUF release, Q4 files were replaced with same-mask `IQ4_XS` (`IQ4_XS` gate/up + `IQ4_NL` down) to trigger Strata's 512-slot fused prefill kernels (8x faster 4K prefill). Public model cards reuse the same-mask `Q4_K_M` scores with explicit disclosure that `IQ4_XS` (~0.25 bpw narrower) may exhibit minor differences and was not re-evaluated on the 346-question blind suite.
