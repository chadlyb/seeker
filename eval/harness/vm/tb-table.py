"""Per-task table for Harbor runs (custom Go tasks or Terminal-Bench): reward, tests passed, time, tokens.

    python3 -I tb-table.py <run dir> [<run dir> ...]       # e.g. ~/eval/runs/tb/custom-flint-r1

Prints one markdown table per run: reward (1 = all hidden tests pass), the verifier's PASSED x/y line,
agent minutes, output tokens, summarizations and any exception. Missing values print as "—".
"""
import glob, json, os, re, sys
from datetime import datetime


def minutes(step):
    if not step or not step.get("started_at") or not step.get("finished_at"):
        return None
    f = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
    return (f(step["finished_at"]) - f(step["started_at"])).total_seconds() / 60


for run in sys.argv[1:]:
    rows = []
    for trial in sorted(glob.glob(os.path.join(run, "*", "*__*", "result.json"))):
        d = json.load(open(trial))
        tdir = os.path.dirname(trial)
        reward = ((d.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        passed = "—"
        out = os.path.join(tdir, "verifier", "test-stdout.txt")
        if os.path.exists(out):
            m = re.findall(r"PASSED (\d+/\d+)", open(out, errors="replace").read())
            passed = m[-1] if m else "—"
        ar = d.get("agent_result") or {}
        meta = ar.get("metadata") or {}
        exc = (d.get("exception_info") or {}).get("exception_type") or ""
        rows.append((d["task_name"].split("/")[-1], reward, passed, minutes(d.get("agent_execution")),
                     ar.get("n_output_tokens"), meta.get("summarization_count"), exc))
    solved = sum(1 for r in rows if r[1] == 1)
    print(f"### {os.path.basename(run.rstrip('/'))}: {solved}/{len(rows)} solved\n")
    print("| Task | reward | tests | agent min | output tokens | summarizations | exception |")
    print("|---|---|---|---|---|---|---|")
    for t, rw, p, mi, ot, sm, ex in rows:
        cell = lambda v, f="{}": "—" if v is None else f.format(v)
        print(f"| {t} | {cell(rw, '{:g}')} | {p} | {cell(mi, '{:.0f}')} | {cell(ot, '{:,}')} | {cell(sm)} | {ex} |")
    print()
