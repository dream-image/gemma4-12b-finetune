#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, statistics
from collections import defaultdict, Counter
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument("--tasks",default="eval_results/blind_review_tasks.csv"); p.add_argument("--mapping",default="eval_results/blind_review_mapping.json"); p.add_argument("--output",default="eval_results/blind_review_summary.json"); args=p.parse_args()
    mapping={m["review_id"]:m for m in json.loads(Path(args.mapping).read_text(encoding="utf-8"))}
    scores=defaultdict(lambda: defaultdict(list)); wins=Counter(); disagreements=[]
    with Path(args.tasks).open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mp=mapping.get(r["review_id"]); 
            if not mp: continue
            for side in ("a","b"):
                model=mp[f"answer_{side}_model"]
                for dim,col in [("correctness","correctness"),("relevance","relevance"),("completeness","completeness"),("instruction","instruction"),("expression","expression")]:
                    val=r.get(f"{col}_{side}")
                    if val: scores[model][dim].append(float(val))
            winner=r.get("winner","").lower()
            if winner in ("a","b"): wins[mp[f"answer_{winner}_model"]]+=1
            elif winner in ("tie","平","平局"): wins["tie"]+=1
    summary={"models":{}, "wins":dict(wins), "disagreement_samples":disagreements}
    for m,dims in scores.items():
        summary["models"][m]={k:sum(v)/len(v) for k,v in dims.items() if v}
        vals=[x for v in dims.values() for x in v]
        summary["models"][m]["overall"]=sum(vals)/len(vals) if vals else 0
    Path(args.output).write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
