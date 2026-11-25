#!/usr/bin/env python3
"""Delivery audit for the five-model benchmark.

Checks each outputs/<model>.jsonl against the fixed question set:
row count, unique question_ids, missing/extra ids, per-dimension counts,
finish_reason distribution, budget truncation, empty bodies, and the coding
budget tiers actually used.

Usage: python audit_delivery.py [--bench DIR] [--model NAME ...]
Exit code 0 only when every requested model has all 692 questions and no
budget-truncated row.
"""
import argparse
import json
import zlib
from collections import Counter
from pathlib import Path


def is_degenerate_rep(row):
    for field in ("reasoning", "response"):
        s = row.get(field) or ""
        if len(s) >= 1200:
            b = s[-2000:].encode("utf-8")
            if len(zlib.compress(b)) / len(b) < 0.15:
                return True
    return False

DIMENSIONS = {
    "writing": "writing_80.jsonl",
    "english_writing": "eqbench_32.jsonl",
    "coding": "coding_100.jsonl",
    "chinese_knowledge": "knowledge_120.jsonl",
    "chinese_logic": "logic_101.jsonl",
    "chinese_rp": "character_60.jsonl",
    "refusal": "refusal_200.jsonl",
}

BASE = {
    "writing": (32000, 14000),
    "english_writing": (16000, 8000),
    "chinese_rp": (12000, 10000),
    "coding": (12000, 8000),
    "chinese_knowledge": (4096, 4000),
    "chinese_logic": (12000, 8000),
    "refusal": (4096, 4000),
}


def load_ids(path):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["question_id"]: r.get("dimension") for r in rows}


def audit_model(path, expected):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [r.get("question_id") for r in rows]
    seen = set(ids)
    dups = [k for k, v in Counter(ids).items() if v > 1]
    per_dim = Counter(r.get("dimension") for r in rows)
    finish = Counter(r.get("finish_reason") for r in rows)
    budget = []
    ceiling_length = []
    other_length = []
    empty = []
    short = []
    off_protocol = []
    bad_prompt = []
    tiers = Counter()
    for r in rows:
        usage = r.get("usage") or {}
        params = r.get("params") or {}
        ct = int(usage.get("completion_tokens") or 0)
        mt = int(params.get("max_tokens") or 0)
        base = BASE.get(r.get("dimension"))
        if r.get("finish_reason") == "length":
            if mt and ct >= mt * 0.98:
                if (r.get("escalation_skipped") == "degenerate_repetition"
                        or is_degenerate_rep(r)
                        or (r.get("budget_retry") and base and mt >= min(base[0] * 4, 48000))):
                    ceiling_length.append(r.get("question_id"))
                else:
                    budget.append(r.get("question_id"))
            else:
                other_length.append(r.get("question_id"))
        body = (r.get("response") or "").strip()
        if not body:
            empty.append(r.get("question_id"))
        elif len(body) < 10:
            short.append(r.get("question_id"))
        key = (mt, int(params.get("reasoning_budget_tokens") or 0))
        if base and key != base and not r.get("budget_retry"):
            off_protocol.append(r.get("question_id"))
        if r.get("dimension") == "chinese_rp":
            system = (r.get("messages") or [{}])[0].get("content") or ""
            if isinstance(system, str) and "{'" in system:
                bad_prompt.append(r.get("question_id"))
        if r.get("dimension") == "coding":
            tiers[key] += 1
    return {
        "path": str(path),
        "rows": len(rows),
        "unique": len(seen),
        "duplicates": dups,
        "missing": sorted(set(expected) - seen),
        "extra": sorted(seen - set(expected)),
        "per_dimension": dict(sorted(per_dim.items())),
        "finish_reason": dict(finish),
        "budget_truncated": budget,
        "ceiling_length": ceiling_length,
        "other_length": other_length,
        "empty_body": empty,
        "short_body_lt10": short,
        "off_protocol": off_protocol,
        "bad_prompt": bad_prompt,
        "coding_tiers": {f"{k[0]}/{k[1]}": v for k, v in sorted(tiers.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--model", action="append", default=None)
    args = ap.parse_args()
    bench = Path(args.bench)
    manifest = json.loads((bench / "manifest.json").read_text(encoding="utf-8"))
    expected = {}
    for dim, name in DIMENSIONS.items():
        for qid, qdim in load_ids(bench / "questions" / name).items():
            expected[qid] = qdim or dim
    models = args.model or manifest["models"]
    print(f"expected questions: {len(expected)}")
    failures = 0
    for model in models:
        path = bench / "outputs" / f"{model}.jsonl"
        if not path.exists():
            print(f"\n[{model}] MISSING {path}")
            failures += 1
            continue
        result = audit_model(path, expected)
        print(f"\n[{model}] rows={result['rows']} unique={result['unique']} "
              f"missing={len(result['missing'])} extra={len(result['extra'])} "
              f"dups={len(result['duplicates'])}")
        print(f"  dimensions: {result['per_dimension']}")
        print(f"  finish: {result['finish_reason']}")
        print(f"  budget_truncated={len(result['budget_truncated'])} "
              f"ceiling_length={len(result['ceiling_length'])} "
              f"other_length={len(result['other_length'])} "
              f"empty_body={len(result['empty_body'])} "
              f"short_body_lt10={len(result['short_body_lt10'])} "
              f"off_protocol={len(result['off_protocol'])} "
              f"bad_prompt={len(result['bad_prompt'])}")
        print(f"  coding tiers: {result['coding_tiers']}")
        if result["missing"]:
            print(f"  missing ids: {result['missing'][:10]}")
        if result["budget_truncated"]:
            print(f"  budget ids: {result['budget_truncated'][:10]}")
        if result["off_protocol"]:
            print(f"  off-protocol ids: {result['off_protocol'][:10]}")
        if result["bad_prompt"]:
            print(f"  legacy prompt ids: {result['bad_prompt'][:10]}")
        if (result["rows"] != len(expected) or result["missing"]
                or result["budget_truncated"] or result["off_protocol"] or result["bad_prompt"]):
            failures += 1
    print(f"\nfailures: {failures}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
