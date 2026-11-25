#!/usr/bin/env python3
"""Build and compare candidate MoE expert masks from 512 RVN IQ3_S CoT routing dumps:
  - M1 (reap_cot_sum): standard REAP sum on full CoT calibration corpus
  - M2 (reap_cot_switch): normalized REAP sum + alpha * normalized switch-window REAP sum
  - M3 (submod_cov): greedy submodular coverage on per-token top-k matrix with higher weight
    on </think> boundary tokens, naturally penalizing co-activated redundant experts.
Evaluates all masks against an independent CoT holdout topk dump (overall + switch window)
and computes Jaccard overlap with the legacy reap_256 / reap_192 masks.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
import numpy as np

L, E, U = 48, 512, 10
N = L * E


def load_dump(p: Path):
    raw = p.read_bytes()
    assert len(raw) >= N * 32, f"{p}: too small ({len(raw)})"
    score = np.frombuffer(raw, np.float64, count=N, offset=0).reshape(L, E)
    count = np.frombuffer(raw, np.int64, count=N, offset=N * 8).reshape(L, E)
    prob = np.frombuffer(raw, np.float64, count=N, offset=N * 16).reshape(L, E)
    ean = np.frombuffer(raw, np.float64, count=N, offset=N * 24).reshape(L, E)
    return score, count, prob, ean


def load_topk(p: Path):
    raw = p.read_bytes()
    l, t, u, e = struct.unpack("<4i", raw[:16])
    ids = np.frombuffer(raw, np.int32, count=l * t * u, offset=16).reshape(l, t, u)
    g = np.frombuffer(raw, np.float32, count=l * t * u, offset=16 + l * t * u * 4).reshape(l, t, u)
    return l, t, u, e, ids, g


def eval_coverage(keep_bool: np.ndarray, ids: np.ndarray, gate: np.ndarray):
    # keep_bool: [L, E], ids: [L, T, U], gate: [L, T, U]
    t = ids.shape[1]
    surv = np.take_along_axis(np.repeat(keep_bool[:, None, :], t, 1), ids, 2).astype(np.float64)
    gn = gate / np.maximum(gate.sum(2, keepdims=True), 1e-12)
    intact = (surv.sum(2) == ids.shape[2]).mean() * 100.0
    mass = (gn * surv).sum(2).mean() * 100.0
    min_surv = surv.sum(2).min()
    ge8 = (surv.sum(2) >= 8).mean() * 100.0
    return intact, mass, ge8, float(min_surv)


def greedy_submodular_layer(ids_l: np.ndarray, gate_l: np.ndarray, base_score_l: np.ndarray, k: int, gamma: float = 0.5):
    """Greedy concave coverage per layer:
    Objective: sum_t (sum_{e in S cap top10(t)} g_{t,e})^gamma + eps * norm_base_score(e).
    When gamma < 1 (e.g. 0.5), covering an under-covered token yields strictly higher marginal
    gain than adding another expert to an already well-covered token, naturally suppressing
    redundant experts while protecting rare switch-boundary tokens.
    """
    t_count, u = ids_l.shape
    gn = gate_l.astype(np.float64)
    gn = gn / np.maximum(gn.sum(1, keepdims=True), 1e-12)

    # Precompute inverted index: expert -> list of (token_idx, weight)
    inv_t = [[] for _ in range(E)]
    inv_w = [[] for _ in range(E)]
    for ti in range(t_count):
        for s in range(u):
            e = int(ids_l[ti, s])
            if 0 <= e < E:
                inv_t[e].append(ti)
                inv_w[e].append(gn[ti, s])
    inv_t = [np.array(x, dtype=np.int32) for x in inv_t]
    inv_w = [np.array(x, dtype=np.float64) for x in inv_w]

    # Small tie-breaker from global REAP saliency so experts unseen in the 8k probe still rank cleanly
    bs = base_score_l / max(base_score_l.sum(), 1e-12)
    eps = 0.05 * t_count

    cov = np.zeros(t_count, dtype=np.float64)
    chosen = []
    avail = np.ones(E, dtype=bool)
    for _ in range(k):
        best_e = -1
        best_gain = -1.0
        for e in range(E):
            if not avail[e]:
                continue
            ts = inv_t[e]
            if ts.size > 0:
                ws = inv_w[e]
                c_old = cov[ts]
                gain = np.sum(np.power(c_old + ws, gamma) - np.power(c_old, gamma)) + eps * bs[e]
            else:
                gain = eps * bs[e]
            if gain > best_gain:
                best_gain = gain
                best_e = e
        chosen.append(best_e)
        avail[best_e] = False
        if inv_t[best_e].size > 0:
            cov[inv_t[best_e]] += inv_w[best_e]
    return sorted(chosen)


def jaccard_avg(a: np.ndarray, b: np.ndarray) -> float:
    inter = (a & b).sum(1)
    union = (a | b).sum(1)
    return float(np.mean(inter / np.maximum(union, 1)) * 100.0)


def save_mask(keep_bool: np.ndarray, path: Path, meta: dict):
    layers = {str(il): [int(i) for i in np.where(keep_bool[il])[0]] for il in range(L)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "layers": layers}, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-full", required=True)
    ap.add_argument("--dump-switch", required=True)
    ap.add_argument("--topk-probe", required=True, help="Calib probe topk for submodular M3")
    ap.add_argument("--topk-hold-full", required=True)
    ap.add_argument("--topk-hold-switch", required=True)
    ap.add_argument("--old-256", default="route/reap_256.json")
    ap.add_argument("--old-192", default="route/reap_192.json")
    ap.add_argument("--out-dir", default="route_out")
    ap.add_argument("--keep", type=int, nargs="+", default=[256, 192])
    args = ap.parse_args()

    sf, cf, pf, ef = load_dump(Path(args.dump_full))
    ss, cs, ps, es = load_dump(Path(args.dump_switch))
    print(f"dump_full  : tokens/layer={pf.sum(1).mean():.0f}, routed={cf.sum(1).mean():.0f}, zero_cnt={(cf==0).sum(1).mean():.1f}, zero_ean={(ef==0).sum(1).mean():.1f}")
    print(f"dump_switch: tokens/layer={ps.sum(1).mean():.0f}, routed={cs.sum(1).mean():.0f}, zero_cnt={(cs==0).sum(1).mean():.1f}, zero_ean={(es==0).sum(1).mean():.1f}")

    _, tp, _, _, id_p, g_p = load_topk(Path(args.topk_probe))
    _, thf, _, _, id_hf, g_hf = load_topk(Path(args.topk_hold_full))
    _, ths, _, _, id_hs, g_hs = load_topk(Path(args.topk_hold_switch))
    print(f"topk_probe={tp}, hold_full={thf}, hold_switch={ths}")

    # Normalize per layer for clean linear combination
    nf = sf / np.maximum(sf.sum(1, keepdims=True), 1e-12)
    ns = ss / np.maximum(ss.sum(1, keepdims=True), 1e-12)
    # Also test hybrid frequency-dampened saliency: score / (count^0.25) to lift rare critical experts
    sf_damp = np.where(cf > 0, sf / np.power(np.maximum(cf, 1), 0.25), 0.0)
    ss_damp = np.where(cs > 0, ss / np.power(np.maximum(cs, 1), 0.25), 0.0)
    nfd = sf_damp / np.maximum(sf_damp.sum(1, keepdims=True), 1e-12)
    nsd = ss_damp / np.maximum(ss_damp.sum(1, keepdims=True), 1e-12)

    old_masks = {}
    for k, op in [(256, args.old_256), (192, args.old_192)]:
        if op and Path(op).exists():
            d = json.loads(Path(op).read_text(encoding="utf-8"))["layers"]
            kb = np.zeros((L, E), dtype=bool)
            for il in range(L):
                kb[il, d[str(il)]] = True
            old_masks[k] = kb

    out_dir = Path(args.out_dir)
    for k in args.keep:
        print(f"\n==================== k = {k} ====================")
        candidates = {}
        if k in old_masks:
            candidates["old_reap131k"] = old_masks[k]

        # M1: standard REAP sum on full CoT
        m1 = np.zeros((L, E), dtype=bool)
        for il in range(L):
            m1[il, np.argsort(-nf[il])[:k]] = True
        candidates["M1_cot_sum"] = m1

        # M2a: full + 1.0 * switch
        sal2a = nf + 1.0 * ns
        m2a = np.zeros((L, E), dtype=bool)
        for il in range(L):
            m2a[il, np.argsort(-sal2a[il])[:k]] = True
        candidates["M2a_sw1.0"] = m2a

        # M2b: full + 2.5 * switch
        sal2b = nf + 2.5 * ns
        m2b = np.zeros((L, E), dtype=bool)
        for il in range(L):
            m2b[il, np.argsort(-sal2b[il])[:k]] = True
        candidates["M2b_sw2.5"] = m2b

        # M2c: freq-dampened (count^-0.25) + 1.5 * switch_damp
        sal2c = nfd + 1.5 * nsd
        m2c = np.zeros((L, E), dtype=bool)
        for il in range(L):
            m2c[il, np.argsort(-sal2c[il])[:k]] = True
        candidates["M2c_damp_sw"] = m2c

        # M3: greedy submodular coverage on calib probe + M2a tie-breaker
        m3 = np.zeros((L, E), dtype=bool)
        for il in range(L):
            chosen = greedy_submodular_layer(id_p[il], g_p[il], sal2a[il], k, gamma=0.5)
            m3[il, chosen] = True
        candidates["M3_submod"] = m3

        print(f"{'mask':14s} | {'full_intact':>11s} {'full_mass':>9s} {'full>=8':>8s} | {'sw_intact':>9s} {'sw_mass':>8s} {'sw>=8':>7s} | {'Jacc_old':>8s}")
        for name, kb in candidates.items():
            fi, fm, fg8, _ = eval_coverage(kb, id_hf, g_hf)
            si, sm, sg8, _ = eval_coverage(kb, id_hs, g_hs)
            jo = jaccard_avg(kb, old_masks[k]) if k in old_masks else 0.0
            print(f"{name:14s} | {fi:10.2f}% {fm:8.2f}% {fg8:7.2f}% | {si:8.2f}% {sm:7.2f}% {sg8:6.2f}% | {jo:7.1f}%")
            if name != "old_reap131k":
                save_mask(kb, out_dir / f"{name}_k{k}.json", {
                    "name": name, "k": k, "full_intact": fi, "full_mass": fm, "sw_intact": si, "sw_mass": sm, "jacc_old": jo
                })


if __name__ == "__main__":
    main()
