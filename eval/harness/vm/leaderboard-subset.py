"""Summarize the pinned leaderboard results (fetch-leaderboard.sh) on our round-1 SWE tasks.

    python3 -I leaderboard-subset.py <leaderboard dir> <round1-ids.json>

Prints a markdown table: each model's full-Verified score and its result on each of our tasks.
"""
import glob, json, os, sys

root, ids_file = sys.argv[1], sys.argv[2]
ids = json.load(open(ids_file))
rows = []
for f in sorted(glob.glob(os.path.join(root, "*", "per_instance_details.json"))):
    entry = os.path.basename(os.path.dirname(f))
    d = json.load(open(f))
    name = entry.split("_", 2)[2]
    full = sum(v["resolved"] for v in d.values()) / 500 * 100
    ours = [d.get(i, {}).get("resolved") for i in ids]
    calls = [d[i]["api_calls"] for i in ids if i in d]
    rows.append((sum(bool(x) for x in ours), name, full, len(d), ours, sum(calls) / max(len(calls), 1)))

short = [i.split("__")[1] for i in ids]
print("| Model | Verified (500) | Ours (20) | Mean calls on ours | " + " | ".join(short) + " |")
print("|---|---|---|---|" + "---|" * len(ids))
for n, name, full, cover, ours, calls in sorted(rows, reverse=True):
    cells = ["✓" if x else ("—" if x is None else "✗") for x in ours]
    note = "" if cover == 500 else f" ({cover} of 500 covered)"
    print(f"| {name}{note} | {full:.1f}% | {n}/20 | {calls:.0f} | " + " | ".join(cells) + " |")
print()
print("Per task, models resolving it:", {s: sum(bool(r[4][k]) for r in rows) for k, s in enumerate(short)})
