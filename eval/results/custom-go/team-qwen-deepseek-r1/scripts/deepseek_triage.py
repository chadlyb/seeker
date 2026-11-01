#!/usr/bin/env python3
"""Ask DeepSeek to turn its unfinished review notes into a final defect list.

Usage: deepseek_triage.py <task> <code-dir> <spec-file> <review-dir>
"""
import json
import os
import pathlib
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from deepseek_review import API, PROMPT

ASK = """Stop analyzing. Your notes above ran out of room before you reached a conclusion.
Write the final report now. List only defects you still believe are real after your analysis, and leave out everything you retracted.
Use the requested format, and report at most 8 defects, most severe first. If none remain, say so."""


def main():
    task, code_dir, spec_file, review_dir = sys.argv[1:5]
    root = pathlib.Path(code_dir)
    sources = sorted(p for p in root.rglob("*.go") if not p.name.endswith("_test.go"))
    code = "\n\n".join(f"--- {p.relative_to(root)} ---\n{p.read_text()}" for p in sources)
    prompt = PROMPT.format(spec=pathlib.Path(spec_file).read_text(), code=code)
    out = pathlib.Path(review_dir)
    notes = (out / f"{task}.md").read_text()
    key = pathlib.Path(os.path.expanduser("~/.config/llama/api-key")).read_text().strip()
    body = json.dumps({
        "model": "deepseek-flash-mac",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": notes},
            {"role": "user", "content": ASK},
        ],
        "temperature": 1.0,
        "max_tokens": 4096,
    }).encode()
    req = urllib.request.Request(API, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        reply = json.loads(resp.read())
    (out / f"{task}.final.md").write_text(reply["choices"][0]["message"]["content"])
    meta = {"task": task, "seconds": round(time.time() - start, 1), "finish": reply["choices"][0]["finish_reason"], "usage": reply["usage"]}
    (out / f"{task}.final.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
