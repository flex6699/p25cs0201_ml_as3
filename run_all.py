"""
run_all.py -- run every question in order and collect one summary file.

    python run_all.py --mode smoke     # ~2 min, random data, checks the code runs
    python run_all.py --mode quick     # reduced budget
    python run_all.py --mode full      # the run whose numbers go in the report

Q3 must run before Q4: it exports the fixed representation Q4 uses.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import config

QUESTIONS = ["q1.py", "q2.py", "q3.py", "q4.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "quick", "smoke"], default="full")
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of q1 q2 q3 q4")
    ap.add_argument("--no-lr-search", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    todo = [q for q in QUESTIONS if args.only is None or q[:2] in args.only]
    log = {}
    for q in todo:
        cmd = [sys.executable, q, "--mode", args.mode]
        if args.no_lr_search:
            cmd.append("--no-lr-search")
        if args.force:
            cmd.append("--force")
        if q == "q4.py":
            cmd += ["--svm-max-iter", "2000000"]    # same cap as the reported run
        print("\n" + "#" * 78 + f"\n# {' '.join(cmd)}\n" + "#" * 78, flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd)
        log[q] = {"returncode": rc, "minutes": round((time.time() - t0) / 60, 2)}
        if rc != 0:
            print(f"!! {q} failed with code {rc}; stopping.")
            break

    # merge the per-question summaries
    merged = {"roll_number": config.ROLL_NUMBER, "seed": config.SEED,
              "mode": args.mode, "runtime": log, "questions": {}}
    for q in QUESTIONS:
        p = Path(config.RESULTS_ROOT) / q[:2] / f"{q[:2]}_summary.json"
        if p.exists():
            merged["questions"][q[:2]] = json.loads(p.read_text())
    out = Path(config.RESULTS_ROOT) / "ALL_RESULTS.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=2, default=str))
    print(f"\n[saved] {out}")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
