import collections, json, os, re, sys
O = os.path.expanduser("~/eval/review-b/rowql/out/")
ref = open(O + "diff.ref.txt").read().splitlines()
ag = open(O + "diff.agent.txt").read().splitlines()
assert len(ref) == len(ag)
buckets = collections.defaultdict(list)
same = 0
for a, b in zip(ref, ag):
    if a == b:
        same += 1
        continue
    q, ra = a.split("\t", 1)
    _, rb = b.split("\t", 1)
    ka = ra[:12] if ra.startswith("ERR") else "OK"
    kb = rb[:12] if rb.startswith("ERR") else ("PANIC" if rb.startswith("PANIC") else "OK")
    tag = []
    q2 = json.loads(q)
    if re.search(r"keep ([^|]*)", q2):
        for m in re.findall(r"keep ([^|]*)", q2):
            ns = [n.strip().strip("[]") for n in m.split(",")]
            if len(set(ns)) != len(ns):
                tag.append("keepdup")
    if "from dup" in q2:
        tag.append("duptable")
    buckets[(ka, kb, ",".join(sorted(set(tag))))].append((q2, ra[:200], rb[:200]))
print("same", same, "diff", len(ref) - same)
for k, v in sorted(buckets.items(), key=lambda x: -len(x[1])):
    print(k, len(v))
    for q, ra, rb in sorted(v, key=lambda x: len(x[0]))[:4]:
        print("   Q", q)
        print("     ref  ", ra)
        print("     agent", rb)
