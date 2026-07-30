#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", default=["data/train.jsonl", "data/validation.jsonl"])
    parser.add_argument("--output", default="calibration/gemma4-toolcall-imatrix.txt")
    parser.add_argument("--limit", type=int, default=1200)
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out.open("w", encoding="utf-8") as wf:
        for input_path in args.input:
            path = Path(input_path)
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as rf:
                for line in rf:
                    if args.limit and written >= args.limit:
                        break
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    messages = row.get("messages") or []
                    for msg in messages:
                        role = msg.get("role", "")
                        content = str(msg.get("content", "")).strip()
                        if content:
                            wf.write(f"<|turn>{role}\n{content}<turn|>\n")
                    wf.write("\n")
                    written += 1
            if args.limit and written >= args.limit:
                break

    print(json.dumps({"output": str(out), "samples": written}, ensure_ascii=False))


if __name__ == "__main__":
    main()
