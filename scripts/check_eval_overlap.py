#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from eval_common import load_jsonl


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def char_ngrams(text: str, n: int = 3) -> set[str]:
    text = norm(text)
    return {text[i:i+n] for i in range(max(0, len(text) - n + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def edit_ratio(a: str, b: str) -> float:
    try:
        from rapidfuzz import fuzz
        return float(fuzz.ratio(a, b))
    except Exception:
        # small dependency-free Levenshtein ratio fallback
        if not a and not b:
            return 100.0
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb)))
            prev = cur
        return 100.0 * (1 - prev[-1] / max(len(a), len(b), 1))


def extract_prompt(row: dict) -> str:
    if "prompt" in row:
        return row["prompt"]
    msgs = row.get("messages") or []
    return "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user")


def token_set(text: str) -> set[str]:
    return set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9_]+", text.lower()))


def should_compare(eval_norm: str, eval_tokens: set[str], cand_norm: str, cand_tokens: set[str]) -> bool:
    if eval_norm == cand_norm:
        return True
    if not eval_norm or not cand_norm:
        return False
    short, long = sorted((eval_norm, cand_norm), key=len)
    if len(short) >= 8 and short in long:
        return True
    if abs(len(eval_norm) - len(cand_norm)) > max(30, int(max(len(eval_norm), len(cand_norm)) * 0.7)):
        return False
    if eval_tokens and cand_tokens and not (eval_tokens & cand_tokens):
        return False
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", default="data/eval/general_eval_v1.jsonl")
    p.add_argument("--train", default="data/train.jsonl")
    p.add_argument("--validation", default="data/validation.jsonl")
    p.add_argument("--test", default="data/test.jsonl")
    p.add_argument("--output-dir", default="eval_results")
    args = p.parse_args()
    eval_rows = load_jsonl(Path(args.eval))
    trainish = []
    for split in ("train", "validation", "test"):
        for row in load_jsonl(Path(getattr(args, split))):
            text = extract_prompt(row)
            trainish.append({
                "split": split,
                "text": text,
                "norm": norm(text),
                "ngrams": char_ngrams(text),
                "tokens": token_set(text),
            })
    review = []
    exact = high = medium = 0
    self_exact = 0
    template_family_counts = Counter(row.get("template_family") for row in eval_rows)
    prompt_counts = Counter(norm(row["prompt"]) for row in eval_rows)
    for row in eval_rows:
        if prompt_counts[norm(row["prompt"])] > 1:
            self_exact += 1
    for row in eval_rows:
        text = row["prompt"]; nt = norm(text); grams = char_ngrams(text)
        tokens = token_set(text)
        for cand in trainish:
            cn = cand["norm"]
            if not should_compare(nt, tokens, cn, cand["tokens"]):
                continue
            if nt == cn:
                risk = "exact"; exact += 1
            else:
                jj = jaccard(grams, cand["ngrams"])
                # 3-gram Jaccard catches near-identical strings cheaply. Only compute
                # edit distance for plausible candidates; pure Python edit distance is slow.
                rr = edit_ratio(nt, cn) if jj >= 0.25 or len(tokens & cand["tokens"]) >= 2 else 0.0
                if rr >= 90 or jj >= 0.80:
                    risk = "high"; high += 1
                elif rr >= 80:
                    risk = "review"; medium += 1
                else:
                    continue
            review.append({"case_id": row["case_id"], "category": row["category"], "template_family": row.get("template_family"), "split": cand["split"], "risk": risk, "eval_prompt": text, "matched_text": cand["text"], "rapidfuzz_ratio": round(edit_ratio(nt, cn), 2), "jaccard_3gram": round(jaccard(grams, cand["ngrams"]), 4)})
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    repeated_template_families = {k: v for k, v in template_family_counts.items() if k and v > 1}
    report = {
        "eval_rows": len(eval_rows),
        "candidate_rows": len(trainish),
        "self_duplicate_prompts": self_exact,
        "repeated_template_families": repeated_template_families,
        "exact_matches": exact,
        "high_risk": high,
        "review_risk": medium,
        "dataset_status": "candidate_for_human_review" if exact == 0 and high == 0 and self_exact == 0 else "needs_deduplication",
    }
    (out / "general_eval_overlap_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "general_eval_overlap_review.csv").open("w", newline="", encoding="utf-8") as f:
        if review:
            writer = csv.DictWriter(f, fieldnames=list(review[0].keys()))
            writer.writeheader(); writer.writerows(review)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
