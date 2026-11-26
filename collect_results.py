"""
collect_results.py -- zip every number and figure so the whole results folder
can be handed back in one file (checkpoints are excluded, they are large).

    python collect_results.py
"""

import zipfile
from pathlib import Path

import config

SKIP_SUFFIX = {".pt", ".npz"}


def main():
    root = Path(config.RESULTS_ROOT)
    if not root.exists():
        raise SystemExit("no results/ folder yet")
    out = Path("assignment3_results.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_dir() or p.suffix.lower() in SKIP_SUFFIX:
                continue
            z.write(p, p.relative_to(root.parent))
            n += 1
    print(f"[saved] {out}  ({n} files, {out.stat().st_size/1e6:.1f} MB)")
    print("Send this zip back and the report can be written directly from it.")


if __name__ == "__main__":
    main()
