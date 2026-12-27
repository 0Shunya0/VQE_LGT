"""
Regenerate every v2 result and figure, in dependency order.

  python scripts/make_all.py            everything; long sweeps resume from .cache/v2 (see README for runtimes without cache)
  python scripts/make_all.py --quick    tests and figures only, from the JSON files already in results/v2
  python scripts/make_all.py --list     print the steps
  python scripts/make_all.py --from STEP / --only STEP [STEP ...]

Each step runs in its own process and logs to .cache/v2/logs/make_all/<step>.log.  The first failure stops the run (exit code 1);
running the same command again resumes.  Nothing here contacts IBM: the hardware scripts are called in dry-run mode only.
In --quick the test files and figure scripts run side by side; otherwise steps run one after another.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, ".cache", "v2", "logs", "make_all")
TESTS = ["foundations", "phase1", "phase2", "phase3", "phase4", "phase5", "phase6"]
FIGURES = ["phase2_figures", "phase3_figures", "phase45_figures", "phase5b_figures"]
RUNS = [f"dryrun_plan{p}_{b}" for p in "AB" for b in ("heron", "nighthawk")]

# (step name, script and arguments; W = takes --workers)
STEPS = [("phase0_foundations", []), ("phase1_ed", []), ("phase1_dmrg", []), ("phase1_report", []), ("phase2_hf", []), ("phase2_v1", []),
         ("phase2_refstates", []), ("phase2_analysis", []), ("phase3_gates", []), ("phase3_lucj", ["W"]), ("phase3_analysis", []),
         ("phase4_gates", ["W"]), ("phase4_gradvar", ["W"]), ("phase4_dla", []), ("phase4_ansatz", ["W"]), ("phase4_penalty", []),
         ("phase5_circuits", ["W"]), ("phase5_noise", ["W12"]), ("phase5_inloop", []), ("phase5_analysis", ["W"]),
         ("phase5b_lucj", ["W"]), ("phase5b_holdout", ["W10"]), ("phase5b_crossover", []), ("phase5b_gradvar", ["W"]), ("melzer_check", [])]


def commands(workers):
    out = []
    for name, extra in STEPS:
        cmd = [f"scripts/{name}.py"]
        for e in extra:                                 # W12: at most 12 workers (memory)
            cmd += ["--workers", str(min(workers, int(e[1:] or workers)))]
        out.append((name, cmd))
    for r in RUNS:
        _, plan, fam = r.split("_")
        out.append((r, [f"scripts/ibm_plan_{plan[-1].lower()}.py", "--mode", "dry-run", "--backend-type", fam, "--run-id", r]))
    out.append(("ibm_analyze", ["scripts/ibm_analyze.py", *RUNS]))
    return out


def quick():
    tests = [(f"test_{t}", ["-m", "pytest", "-q", "-p", "no:cacheprovider", f"tests/test_{t}.py"]) for t in TESTS]
    return tests, [(f, [f"scripts/{f}.py"]) for f in FIGURES]


def run(step):
    name, cmd = step
    t = time.time()
    path = os.path.join(LOGS, name + ".log")
    with open(path, "w", encoding="utf-8") as f:
        code = subprocess.run([sys.executable, *cmd], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1",
                              OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")).returncode
    with open(path, encoding="utf-8", errors="replace") as f:
        tail = [q for q in f.read().splitlines() if q.strip()][-1:]
    print(f"{'ok  ' if code == 0 else 'FAIL'} {name:<24s} {time.time() - t:8.1f} s  {tail[0][:110] if tail else ''}", flush=True)
    return code == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", metavar="STEP")
    ap.add_argument("--only", nargs="+", metavar="STEP")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    tests, figs = quick()
    steps = [] if a.quick else commands(a.workers)
    names = [s[0] for s in steps]
    for q in (a.only or []) + ([a.start] if a.start else []):
        if q not in names:
            ap.error(f"unknown step {q}; see --list")
    if a.only:
        steps, tests, figs = [s for s in steps if s[0] in a.only], [], []
    elif a.start:
        steps = steps[names.index(a.start):]
    if a.list:
        for n, c in steps + figs + tests:
            print(f"{n:<24s} python {' '.join(c)}")
        return
    os.makedirs(LOGS, exist_ok=True)
    t = time.time()
    for s in steps:
        if not run(s):
            sys.exit(f"stopped at {s[0]}; log: {os.path.join(LOGS, s[0] + '.log')}")
    with ThreadPoolExecutor(4) as pool:
        ok = list(pool.map(run, figs + tests))
    print(f"{'all steps passed' if all(ok) else 'FAILURES above'}, {time.time() - t:.0f} s")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
