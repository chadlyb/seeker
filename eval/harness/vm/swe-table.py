"""Per-task table for SWE runs: result, steps and wall-clock minutes per run.

    python3 -I swe-table.py <runs dir> <round1-ids.json> <run> [<run> ...]
"""
import glob, json, os, re, sys
from datetime import datetime

root, ids_file, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
ids = json.load(open(ids_file))

def load(run):
    d = os.path.join(root, run)
    rep = {}
    for f in glob.glob(os.path.join(d, "eval", "*.json")):
        j = json.load(open(f))
        if "resolved_ids" in j:
            rep = j
    resolved = set(rep.get("resolved_ids", []))
    notes = open(os.path.join(d, "MANUAL-NOTES.txt")).read() if os.path.exists(os.path.join(d, "MANUAL-NOTES.txt")) else ""
    # wall time: container start -> trajectory saved, from every minisweagent log segment
    start, mins = {}, {}
    for line in open(os.path.join(d, "minisweagent.log"), errors="replace"):
        m = re.match(r"(\S+ \S+),\d+ .*docker run -d --name \S+ .*sweb\.eval\.x86_64\.(\S+?)_1776_(\S+?):latest", line)
        if m:
            start[f"{m[2]}__{m[3]}"] = datetime.fromisoformat(m[1])
        m = re.match(r"(\S+ \S+),\d+ .*Saved trajectory to .*/([^/]+)\.traj\.json", line)
        if m and m[2] in start:
            mins[m[2]] = (datetime.fromisoformat(m[1]) - start[m[2]]).total_seconds() / 60
    out = {}
    for i in ids:
        steps = None
        for t in glob.glob(os.path.join(d, i, "*.traj.json")):
            steps = sum(1 for m in json.load(open(t)).get("messages", []) if m.get("role") == "assistant")
        if i in resolved: res = "✓"
        elif i in notes and "context" in notes.split(i, 1)[1][:200].lower(): res = "ctx"
        elif steps is None: res = "—"
        else: res = "✗"
        out[i] = (res, steps, mins.get(i))
    return out

data = {r: load(r) for r in runs}
print("| Task | " + " | ".join(f"{r} | steps | min" for r in runs) + " |")
print("|---|" + "---|---|---|" * len(runs))
for i in ids:
    cells = []
    for r in runs:
        res, steps, m = data[r][i]
        cells += [res, "" if steps is None else str(steps), "" if m is None else f"{m:.0f}"]
    print(f"| {i.split('__')[1]} | " + " | ".join(cells) + " |")
for r in runs:
    v = data[r].values()
    ms = [m for _, _, m in v if m is not None]
    print(f"\n{r}: resolved {sum(x[0]=='✓' for x in v)}/20, context exhausted {sum(x[0]=='ctx' for x in v)}, "
          f"timed tasks {len(ms)}, median {sorted(ms)[len(ms)//2]:.1f} min, total {sum(ms)/60:.1f} h")
