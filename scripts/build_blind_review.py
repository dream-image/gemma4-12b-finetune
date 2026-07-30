#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from eval_common import load_jsonl


def read_preds(paths: list[str]) -> dict[tuple[str, str], str]:
    out = {}
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            r=json.loads(line); out[(r["model"], r["case_id"])] = r.get("prediction","")
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--eval", default="data/eval/general_eval_v1.jsonl")
    p.add_argument("--prediction-files", nargs="+", required=True)
    p.add_argument("--pairs", nargs="+", required=True, help="format modelA,modelB")
    p.add_argument("--sample-size", type=int, default=140)
    p.add_argument("--output-dir", default="eval_results")
    p.add_argument("--seed", type=int, default=42)
    args=p.parse_args(); rng=random.Random(args.seed)
    cases=load_jsonl(Path(args.eval)); by_cat=defaultdict(list)
    for c in cases: by_cat[c["category"]].append(c)
    sampled=[]
    per=max(1,args.sample_size//max(1,len(by_cat)))
    for xs in by_cat.values(): sampled.extend(rng.sample(xs, min(per,len(xs))))
    sampled=sampled[:args.sample_size]
    preds=read_preds(args.prediction_files)
    tasks=[]; mapping=[]
    for pair_id,pair in enumerate(args.pairs,1):
        a,b=pair.split(",",1)
        for c in sampled:
            order=[a,b]; rng.shuffle(order)
            tasks.append({"review_id":f"R{pair_id}_{c['case_id']}","case_id":c["case_id"],"category":c["category"],"difficulty":c["difficulty"],"prompt":c["prompt"],"answer_a":preds.get((order[0],c["case_id"]),"") ,"answer_b":preds.get((order[1],c["case_id"]),"") ,"correctness_a":"","correctness_b":"","relevance_a":"","relevance_b":"","completeness_a":"","completeness_b":"","instruction_a":"","instruction_b":"","expression_a":"","expression_b":"","winner":"","reviewer_id":""})
            mapping.append({"review_id":tasks[-1]["review_id"],"answer_a_model":order[0],"answer_b_model":order[1]})
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    with (out/"blind_review_tasks.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(tasks[0].keys())); w.writeheader(); w.writerows(tasks)
    (out/"blind_review_mapping.json").write_text(json.dumps(mapping,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (out/"blind_review_template.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(tasks[0].keys())); w.writeheader()
    print(f"wrote {len(tasks)} blind review tasks")
if __name__=="__main__": main()
