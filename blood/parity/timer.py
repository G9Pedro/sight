#!/usr/bin/python3 -I
# Runs a program and appends its wall and CPU seconds (all threads) to the file $TIMES names.
import os, sys, time

start = time.perf_counter()
pid = os.posix_spawn(sys.argv[1], sys.argv[1:], os.environ)
_, status, used = os.wait4(pid, 0)
wall = time.perf_counter() - start
with open(os.environ["TIMES"], "a") as out:
    out.write(f"{wall} {used.ru_utime + used.ru_stime}\n")
code = os.waitstatus_to_exitcode(status)
sys.exit(code if code >= 0 else 128 - code)
