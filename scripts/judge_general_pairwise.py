#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, random, urllib.request
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument("--input",required=True); p.add_argument("--judge-model",required=True); p.add_argument("--base-url",required=True); p.add_argument("--output",default="eval_results/general_judge_results.jsonl"); p.add_argument("--api-key-env",default="JUDGE_API_KEY"); p.add_argument("--seed",type=int,default=42); args=p.parse_args()
    key=os.environ.get(args.api_key_env); rng=random.Random(args.seed)
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    with Path(args.input).open(encoding="utf-8") as fin, out.open("a",encoding="utf-8") as fout:
        for line in fin:
            r=json.loads(line); answers=[("A",r.get("answer_a","")),("B",r.get("answer_b",""))]; rng.shuffle(answers)
            prompt=f"请比较两个匿名回答，输出 JSON: {{winner:A/B/tie, reason:string}}。\n问题：{r.get('prompt')}\nA:{answers[0][1]}\nB:{answers[1][1]}"
            payload={"model":args.judge_model,"messages":[{"role":"user","content":prompt}],"temperature":0}
            req=urllib.request.Request(args.base_url.rstrip("/")+"/chat/completions",data=json.dumps(payload,ensure_ascii=False).encode(),headers={"Content-Type":"application/json", **({"Authorization":"Bearer "+key} if key else {})})
            try:
                body=json.loads(urllib.request.urlopen(req,timeout=120).read().decode())
                content=body["choices"][0]["message"]["content"]
            except Exception as e:
                content=json.dumps({"error":repr(e)},ensure_ascii=False)
            fout.write(json.dumps({"case_id":r.get("case_id"),"judge_raw":content},ensure_ascii=False)+"\n")
    print(out)
if __name__=="__main__": main()
