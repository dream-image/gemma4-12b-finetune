#!/usr/bin/env python3
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an Ollama chat model on messages JSONL data.")
    parser.add_argument("--model", default="gemma4-e2b-toolcall-r16:q4")
    parser.add_argument("--input", default="data/test.jsonl")
    parser.add_argument("--output-dir", default="eval_results")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--api", choices=["generate", "chat"], default="generate")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N rows. 0 means all rows.")
    parser.add_argument("--timeout", type=float, default=180)
    return parser.parse_args()


def canonical_json(text):
    try:
        return json.dumps(json.loads(text), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except json.JSONDecodeError:
        return None


def expected_kind(text):
    parsed = canonical_json(text)
    if parsed is None:
        return "text"
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return "text"
    if isinstance(obj, dict) and "tool_name" in obj and "arguments" in obj:
        return "tool_call"
    return "json"


def ollama_chat(host, model, messages, timeout):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0,
            "top_p": 1,
            "num_predict": 256,
        },
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body.get("message", {}).get("content", "")


def render_gemma4_prompt(messages):
    parts = []
    for message in messages:
        role = "model" if message["role"] == "assistant" else message["role"]
        parts.append(f"<|turn>{role}\n{message['content'].strip()}<turn|>\n")
    return "".join(parts)


def strip_generated_turn(text):
    text = text.strip()
    if text.startswith("<|turn>model"):
        text = text[len("<|turn>model") :].lstrip()
    if text.startswith("<|turn>assistant"):
        text = text[len("<|turn>assistant") :].lstrip()
    if text.startswith("model\n"):
        text = text[len("model\n") :].lstrip()
    if text.startswith("assistant\n"):
        text = text[len("assistant\n") :].lstrip()
    return text.split("<turn|>", 1)[0].strip()


def ollama_generate(host, model, prompt, timeout):
    payload = {
        "model": model,
        "prompt": prompt,
        "raw": True,
        "stream": False,
        "options": {
            "temperature": 0,
            "top_p": 1,
            "num_predict": 256,
            "stop": ["<turn|>"],
        },
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body.get("response", "")


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe_model = args.model.replace("/", "_").replace(":", "_")
    predictions_path = output_dir / f"{safe_model}-{stamp}.jsonl"
    summary_path = output_dir / f"{safe_model}-{stamp}.summary.json"

    total = 0
    exact = 0
    json_exact = 0
    expected_json = 0
    valid_json = 0
    expected_tool = 0
    tool_name_exact = 0
    started = time.time()

    with input_path.open("r", encoding="utf-8") as fin, predictions_path.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin, start=1):
            if args.limit and total >= args.limit:
                break
            row = json.loads(line)
            messages = row["messages"]
            prompt_messages = [m for m in messages if m["role"] != "assistant"]
            expected = next(m["content"] for m in reversed(messages) if m["role"] == "assistant")

            try:
                if args.api == "chat":
                    prediction = ollama_chat(args.host, args.model, prompt_messages, args.timeout).strip()
                else:
                    prompt = render_gemma4_prompt(prompt_messages)
                    prediction = strip_generated_turn(
                        ollama_generate(args.host, args.model, prompt, args.timeout)
                    )
                error = None
            except (urllib.error.URLError, TimeoutError) as exc:
                prediction = ""
                error = repr(exc)

            expected_norm = expected.strip()
            prediction_norm = prediction.strip()
            expected_json_norm = canonical_json(expected_norm)
            prediction_json_norm = canonical_json(prediction_norm)
            kind = expected_kind(expected_norm)

            is_exact = prediction_norm == expected_norm
            is_json_exact = expected_json_norm is not None and prediction_json_norm == expected_json_norm
            is_valid_json = prediction_json_norm is not None

            total += 1
            exact += int(is_exact)
            json_exact += int(is_json_exact)
            expected_json += int(expected_json_norm is not None)
            valid_json += int(expected_json_norm is not None and is_valid_json)

            expected_tool_name = None
            prediction_tool_name = None
            if kind == "tool_call":
                expected_tool += 1
                expected_tool_name = json.loads(expected_norm).get("tool_name")
                if is_valid_json:
                    prediction_tool_name = json.loads(prediction_norm).get("tool_name")
                tool_name_exact += int(expected_tool_name == prediction_tool_name)

            record = {
                "index": idx,
                "kind": kind,
                "expected": expected_norm,
                "prediction": prediction_norm,
                "exact_match": is_exact,
                "json_exact_match": is_json_exact,
                "valid_json": is_valid_json,
                "expected_tool_name": expected_tool_name,
                "prediction_tool_name": prediction_tool_name,
                "error": error,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

            if total % 25 == 0:
                print(f"evaluated={total} exact={exact / total:.4f} json_exact={json_exact / total:.4f}", flush=True)

    summary = {
        "model": args.model,
        "api": args.api,
        "input": str(input_path),
        "total": total,
        "exact_match": exact,
        "exact_match_rate": exact / total if total else 0,
        "json_exact_match": json_exact,
        "json_exact_match_rate": json_exact / total if total else 0,
        "expected_json": expected_json,
        "valid_json_when_expected": valid_json,
        "valid_json_when_expected_rate": valid_json / expected_json if expected_json else 0,
        "expected_tool_calls": expected_tool,
        "tool_name_exact": tool_name_exact,
        "tool_name_exact_rate": tool_name_exact / expected_tool if expected_tool else 0,
        "seconds": round(time.time() - started, 3),
        "predictions_path": str(predictions_path),
        "summary_path": str(summary_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
