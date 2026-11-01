#!/usr/bin/env python3
"""Ask the served DeepSeek build to review a task's code against its spec, without tools or tests.

Usage: deepseek_review.py <task> <code-dir> <spec-file> <out-dir>
"""
import json
import os
import pathlib
import sys
import time
import urllib.request

API = "http://192.168.0.169:8080/v1/chat/completions"
PROMPT = """You are reviewing Go code that another engineer wrote for the specification below.
You cannot run anything. Read the code closely and find real defects.

Report each defect in this format:

### D<n>: <one-line title>
- Location: file and function
- Trigger: a concrete input or sequence that shows the defect
- Expected: what the specification requires, quoting it where you can
- Actual: what this code does, and why
- Fix: the smallest change that fixes it

Report only defects you can justify from the code and the specification. Order them from most to least severe.
Don't report style preferences. If you find no defects, say so.

<specification>
{spec}
</specification>

<code>
{code}
</code>
"""


def main():
    task, code_dir, spec_file, out_dir = sys.argv[1:5]
    root = pathlib.Path(code_dir)
    sources = sorted(p for p in root.rglob("*.go") if not p.name.endswith("_test.go"))
    code = "\n\n".join(f"--- {p.relative_to(root)} ---\n{p.read_text()}" for p in sources)
    prompt = PROMPT.format(spec=pathlib.Path(spec_file).read_text(), code=code)
    key = pathlib.Path(os.path.expanduser("~/.config/llama/api-key")).read_text().strip()
    body = json.dumps({
        "model": "deepseek-flash-mac",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "max_tokens": 16384,
    }).encode()
    req = urllib.request.Request(API, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(req, timeout=7200) as resp:
        reply = json.loads(resp.read())
    elapsed = time.time() - start
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{task}.md").write_text(reply["choices"][0]["message"]["content"])
    meta = {"task": task, "seconds": round(elapsed, 1), "finish": reply["choices"][0]["finish_reason"], "usage": reply["usage"]}
    (out / f"{task}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
