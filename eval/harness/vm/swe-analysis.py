"""Cross-model analysis of round-1 SWE runs: per-task scores, paired comparisons, tokens and time.

    python3 -I swe-analysis.py <runs dir> <round1-ids.json> <leaderboard dir>

Model groups are fixed below (runs of one model under one protocol). Prints markdown.
"""
import glob, json, math, os, random, re, sys
from datetime import datetime

runs_dir, ids_file, lb_dir = sys.argv[1:4]
ids = json.load(open(ids_file))
short = {i: i.split("__")[1] for i in ids}

GROUPS = {"Qwen3.8": ["qwen-r1", "qwen-r2"], "Flint": ["flint-r1", "flint-r2"],
          "Coder-Next@100": ["coder-r1"], "Coder-Next@250": ["coder-r2"]}


def resolved_ids(run):
    f = glob.glob(os.path.join(runs_dir, run, "eval", f"*.{run}.json"))[0]
    return set(json.load(open(f))["resolved_ids"])


def run_stats(run):
    """Tokens and steps over tasks with a trajectory (context-ended tasks have none)."""
    comp = prompt_new = steps = tasks = 0
    for i in ids:
        f = os.path.join(runs_dir, run, i, f"{i}.traj.json")
        if not os.path.exists(f):
            continue
        tasks += 1
        for m in json.load(open(f))["messages"]:
            if m.get("role") != "assistant":
                continue
            steps += 1
            r = (m.get("extra") or {}).get("response") or {}
            comp += (r.get("usage") or {}).get("completion_tokens") or 0
            prompt_new += (r.get("timings") or {}).get("prompt_n") or 0
    return dict(comp=comp, prompt_new=prompt_new, steps=steps, tasks=tasks)


def log_span_h(run):
    ts = [l[:23] for l in open(os.path.join(runs_dir, run, "minisweagent.log"), errors="replace")
          if re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}", l)]
    fmt = "%Y-%m-%d %H:%M:%S,%f"
    return (datetime.strptime(ts[-1], fmt) - datetime.strptime(ts[0], fmt)).total_seconds() / 3600


res = {r: resolved_ids(r) for g in GROUPS.values() for r in g}
score = {g: {i: sum(i in res[r] for r in rs) / len(rs) for i in ids} for g, rs in GROUPS.items()}

# Published per-task solve counts (12 models, see RESULTS-CODING.md; Gemini 3 Pro excluded there)
pub = {i: 0 for i in ids}
for f in glob.glob(os.path.join(lb_dir, "*", "per_instance_details.json")):
    if "gemini-3-pro" in f:
        continue
    d = json.load(open(f))
    for i in ids:
        pub[i] += bool(d.get(i, {}).get("resolved"))

print("## Per task (share of runs solved; published = models of 12 solving it)\n")
print("| Task | published | " + " | ".join(GROUPS) + " |")
print("|---|---|" + "---|" * len(GROUPS))
for i in sorted(ids, key=lambda i: -pub[i]):
    print(f"| {short[i]} | {pub[i]} | " + " | ".join(f"{score[g][i]:g}" for g in GROUPS) + " |")
print("| **Mean /20** | | " + " | ".join(f"**{sum(score[g].values()):g}**" for g in GROUPS) + " |")


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    p = sum(math.comb(n, j) for j in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(a, b, B=20000, seed=1):
    d = [score[a][i] - score[b][i] for i in ids]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in ids) for _ in range(B))
    lo, hi = boots[int(0.025 * B)], boots[int(0.975 * B)]
    better = sum(x > 0 for x in d); worse = sum(x < 0 for x in d)
    mc = []
    for ra in GROUPS[a]:
        for rb in GROUPS[b]:
            only_a = len(res[ra] - res[rb]); only_b = len(res[rb] - res[ra])
            mc.append((ra, rb, only_a, only_b, binom_two_sided(min(only_a, only_b), only_a + only_b)))
    return sum(d), lo, hi, better, worse, binom_two_sided(min(better, worse), better + worse), mc


print("\n## Paired comparisons (tasks as the unit)\n")
print("| A vs B | diff (tasks/run) | 95% bootstrap CI | tasks A better / B better | sign test p | exact McNemar per run pair |")
print("|---|---|---|---|---|---|")
for a, b in [("Flint", "Qwen3.8"), ("Coder-Next@250", "Qwen3.8"), ("Flint", "Coder-Next@250")]:
    diff, lo, hi, bt, wr, p, mc = compare(a, b)
    mcs = "; ".join(f"{ra}/{rb}: {x}–{y}, p={q:.2f}" for ra, rb, x, y, q in mc)
    print(f"| {a} vs {b} | {diff:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {bt} / {wr} | {p:.2f} | {mcs} |")

print("\n## Tokens and steps (tasks with a trajectory; context-ended tasks excluded)\n")
print("| Run | resolved | tasks counted | steps | output tokens | new prompt tokens | output tokens per solve | log span (h) |")
print("|---|---|---|---|---|---|---|---|")
for g, rs in GROUPS.items():
    for r in rs:
        s = run_stats(r)
        n = len(res[r])
        print(f"| {r} | {n} | {s['tasks']} | {s['steps']} | {s['comp']/1e3:,.0f}K | {s['prompt_new']/1e6:,.2f}M | "
              f"{(s['comp']/n/1e3 if n else float('nan')):,.0f}K | {log_span_h(r):.1f} |")
