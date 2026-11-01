# Measures peak RSS of each binary in a fresh forked child of this small process.
# A Go test harness cannot measure this: ru_maxrss survives exec, so it reports
# the harness's own high-water mark. Usage: rss.py BIN DIR [BIN DIR ...]
import os
import resource
import subprocess
import sys
import time

a = sys.argv[1:]
for bin_, d in zip(a[0::2], a[1::2]):
    pid = os.fork()
    if pid == 0:
        t = time.time()
        p = subprocess.run([bin_, "-top", "1", d], capture_output=True, text=True)
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        print(f"{bin_} {d}: code={p.returncode} peakRSS={ru.ru_maxrss >> 10}MiB "
              f"t={time.time() - t:.2f}s stdout={p.stdout!r} stderr={p.stderr[:90]!r}", flush=True)
        os._exit(0)
    os.waitpid(pid, 0)
