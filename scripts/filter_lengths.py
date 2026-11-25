#!/usr/bin/env python3
"""Drop rows that must be rerun, for two independent reasons:

1. Budget truncation: finish_reason=length and completion hit max_tokens.
   Other length rows (thinking-budget cap, engine quirks) are kept: rerunning
   them with the same parameters reproduces the same cut.
2. Off-protocol parameters: a row whose max_tokens/reasoning budget is neither
   the dimension baseline nor a budget-escalated retry. Early cohorts used
   different settings, and mixing them breaks cross-model comparability.

Escalated retries are recognised by the presence of the budget_retry field.
"""
import json
import sys
import zlib
from pathlib import Path


def is_degenerate_rep(row):
    for field in ("reasoning", "response"):
        s = row.get(field) or ""
        if len(s) >= 1200:
            b = s[-2000:].encode("utf-8")
            if len(zlib.compress(b)) / len(b) < 0.15:
                return True
    return False

BASE = {
    "writing": (32000, 14000),
    "english_writing": (16000, 8000),
    "chinese_rp": (12000, 10000),
    "coding": (12000, 8000),
    "chinese_knowledge": (4096, 4000),
    "chinese_logic": (12000, 8000),
    "refusal": (4096, 4000),
}


def is_budget(row):
    if row.get("finish_reason") != "length":
        return False
    usage = row.get("usage") or {}
    completion = int(usage.get("completion_tokens") or 0)
    max_tokens = int((row.get("params") or {}).get("max_tokens") or 0)
    if not (max_tokens > 0 and completion >= max_tokens * 0.98):
        return False
    if row.get("escalation_skipped") == "degenerate_repetition" or is_degenerate_rep(row):
        return False
    # Rows that already exhausted run_local.py's 2-step escalation (4x base or 48k cap)
    # represent genuine generation ceiling/degeneration and are recorded as-is.
    base = BASE.get(row.get("dimension"))
    if row.get("budget_retry") and base:
        ceiling = min(base[0] * 4, 48000)
        if max_tokens >= ceiling:
            return False
    return True


def is_off_protocol(row):
    base = BASE.get(row.get("dimension"))
    if not base:
        return False
    params = row.get("params") or {}
    key = (int(params.get("max_tokens") or 0), int(params.get("reasoning_budget_tokens") or 0))
    return key != base and not row.get("budget_retry")


def has_bad_prompt(row):
    messages = row.get("messages") or []
    for message in messages:
        if not isinstance(message.get("content"), str):
            return True
    if row.get("dimension") == "chinese_rp" and messages:
        system = messages[0].get("content") or ""
        if isinstance(system, str) and "{'" in system:
            return True
    return False


p = Path(sys.argv[1])
qdir = Path(__file__).resolve().parent / "questions"
valid_qids = set()
if qdir.exists():
    for qp in sorted(qdir.glob("*.jsonl")):
        for l in qp.read_text(encoding="utf-8").splitlines():
            if l.strip():
                valid_qids.add(json.loads(l)["question_id"])

rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
extra_drop = [r for r in rows if valid_qids and r.get("question_id") not in valid_qids]
extra_ids = {id(r) for r in extra_drop}
budget_drop = [r for r in rows if id(r) not in extra_ids and is_budget(r)]
budget_ids = {id(r) for r in budget_drop}
protocol_drop = [r for r in rows if id(r) not in (extra_ids | budget_ids) and is_off_protocol(r)]
protocol_ids = {id(r) for r in protocol_drop}
prompt_drop = [r for r in rows if id(r) not in (extra_ids | budget_ids | protocol_ids) and has_bad_prompt(r)]
dropped = extra_ids | budget_ids | protocol_ids | {id(r) for r in prompt_drop}
candidates = [r for r in rows if id(r) not in dropped]
dedup = {}
for r in candidates:
    dedup[r.get("question_id")] = r
keep = list(dedup.values())

if extra_drop:
    (p.parent / (p.stem + ".extra_removed.jsonl")).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in extra_drop), encoding="utf-8")
if budget_drop:
    (p.parent / (p.stem + ".length_removed.jsonl")).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in budget_drop), encoding="utf-8")
if protocol_drop:
    (p.parent / (p.stem + ".protocol_removed.jsonl")).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in protocol_drop), encoding="utf-8")
if prompt_drop:
    (p.parent / (p.stem + ".prompt_removed.jsonl")).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prompt_drop), encoding="utf-8")
p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
print(f"{p.name}: kept {len(keep)}, removed {len(rows) - len(keep)} total "
      f"(extra {len(extra_drop)}, budget {len(budget_drop)}, protocol {len(protocol_drop)}, prompt {len(prompt_drop)})")
