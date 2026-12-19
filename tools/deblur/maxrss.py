#!/usr/bin/env python3
"""Run a command and print its wall time and peak resident memory to stderr.

  maxrss.py COMMAND [ARGS...]
"""
import resource
import subprocess
import sys
import time

t0 = time.perf_counter()
rc = subprocess.call(sys.argv[1:])
wall = time.perf_counter() - t0
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"maxrss: wall {wall:.1f} s, cpu {ru.ru_utime + ru.ru_stime:.1f} s, peak RSS {ru.ru_maxrss / 1024:.0f} MB",
      file=sys.stderr)
sys.exit(rc)
