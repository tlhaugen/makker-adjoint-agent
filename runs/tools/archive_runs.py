"""Copy the Makker trace and the workspace of every full run into runs/v0.5/full/archive/.

The .eval logs do not contain the files an agent wrote: those stay in the run's
workspace, which Makker puts in the system's temp folder (macOS deletes old files
there), and the full tool trace sits in Makker's state folder. This copies both
next to the logs so the grading and the analysis do not depend on either.
The Julia environment inside each workspace (.makker/) and files over 20 MB are skipped.

The archive folders are named after the condition, so do not browse them before
the manual grading is done; grade from the blind export instead.

Usage (from makker/):
    uv run python ../runs/tools/archive_runs.py
"""

import csv
import os
import shutil
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

from makker.eval.solver import STORE_TRACE_DB, STORE_WORKSPACE

FULL = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../runs/v0.5/full")
ARCHIVE = FULL / "archive"
BATCHES = ("A", "B", "A2", "B2")
SKIP_DIRS = {".makker", ".julia", "__pycache__", ".git", ".ipynb_checkpoints"}
MAX_BYTES = 20_000_000


def copy_tree(src: Path, dst: Path) -> tuple[int, list[str]]:
    copied, skipped = 0, []
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            p = Path(root) / name
            rel = p.relative_to(src)
            try:
                if p.is_symlink() or p.stat().st_size > MAX_BYTES:
                    skipped.append(str(rel))
                    continue
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst / rel)
                copied += 1
            except OSError as err:
                skipped.append(f"{rel} ({err.__class__.__name__})")
    return copied, skipped


rows = []
for batch in BATCHES:
    for path in sorted((FULL / batch).glob("*.eval")):
        log = read_eval_log(path)
        for s in log.samples or []:
            name = f"{log.eval.task.replace('/', '_')}_e{s.epoch:02d}"
            dest = ARCHIVE / batch / name
            trace_db = s.store.get(STORE_TRACE_DB)
            workspace = s.store.get(STORE_WORKSPACE)
            status = []
            n_trace = n_ws = 0
            if trace_db and Path(trace_db).exists():
                n_trace, _ = copy_tree(Path(trace_db).parent, dest / "trace")
                status.append(f"trace {n_trace} files")
            else:
                status.append("TRACE MISSING")
            if workspace and Path(workspace).exists():
                n_ws, skipped = copy_tree(Path(workspace), dest / "workspace")
                status.append(f"workspace {n_ws} files" + (f", skipped {skipped}" if skipped else ""))
            else:
                status.append("WORKSPACE MISSING")
            if s.error:
                status.append("(run ended with an error)")
            print(f"{batch:3s} {name:40s} " + "; ".join(status))
            rows.append({
                "batch": batch, "task": log.eval.task, "epoch": s.epoch, "sample_id": s.id,
                "eval_file": path.name, "archive": str(dest.relative_to(FULL)),
                "trace_files": n_trace, "workspace_files": n_ws,
                "trace_src": trace_db or "", "workspace_src": workspace or "",
            })

ARCHIVE.mkdir(parents=True, exist_ok=True)
with open(ARCHIVE / "index.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

missing_t = sum(r["trace_files"] == 0 for r in rows)
missing_w = sum(r["workspace_files"] == 0 for r in rows)
print(f"\n{len(rows)} runs; trace missing for {missing_t}, workspace missing for {missing_w}.")
print(f"Index written to {ARCHIVE / 'index.csv'}")
