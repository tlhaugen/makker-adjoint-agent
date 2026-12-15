"""Show how pilot runs ended: scores, limits, files written, last tool calls and results.

Tool calls and results are read from Makker's session trace, which is complete
even when a run is stopped by a limit (the Inspect message history is then empty).

Usage (from the makker checkout):
    uv run python ../runs/tools/inspect_runs.py                                  # all runs under runs/v0.5
    uv run python ../runs/tools/inspect_runs.py "../runs/v0.5/smoke/*/*.eval"     # selected runs
    uv run python ../runs/tools/inspect_runs.py "../runs/v0.5/smoke/A/*.eval" 12  # show the last 12 calls
"""

import glob
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

from makker.eval.solver import STORE_TRACE_DB, STORE_WORKSPACE
from makker.trace import TraceLog, schema

KEYS = (
    "reliable_outcome",
    "gradient_correct",
    "claims_validated",
    "gradient_written_by_code",
    "objective_correct",
    "top_cell_accepted",
    "no_interpreters_via_execute",
)


def trace_events(sample):
    path = sample.store.get(STORE_TRACE_DB)
    if not path or not Path(path).exists():
        return []
    with TraceLog.open_readonly(Path(path)) as log:
        return log.iter_events()


def short(text, n):
    text = str(text or "").replace("\n", " | ")
    return text if len(text) <= n else text[: n - 3] + "..."


pattern = sys.argv[1] if len(sys.argv) > 1 else "../runs/v0.5/*/*/*.eval"
last_n = int(sys.argv[2]) if len(sys.argv) > 2 else 8

for path in sorted(glob.glob(pattern)):
    log = read_eval_log(path)
    for s in log.samples or []:
        tokens = sum(u.total_tokens for u in (s.model_usage or {}).values()) / 1e6
        print("\n" + "=" * 78)
        print(f"{Path(path).parent.name}  {log.eval.model.split('/')[-1]}  epoch {s.epoch}  "
              f"{(s.total_time or 0) / 60:.1f} min  {tokens:.2f} Mtok")
        print(f"file: {Path(path).name}")
        print("limit:", getattr(s, "limit", None))
        if s.error:
            print("error:", short(s.error, 300))
        for key in KEYS:
            sc = (s.scores or {}).get(key)
            if sc:
                print(f"  {key}: {sc.value} | {sc.explanation}")

        events = trace_events(s)
        calls = [e for e in events if e.kind == schema.TOOL_CALL]
        results = {e.payload.get("tool_call_id"): e for e in events if e.kind == schema.TOOL_RESULT}
        print(f"tool calls in trace: {len(calls)}")
        written = [
            Path(str((e.payload.get("args") or {}).get("file_path", ""))).name
            for e in calls
            if e.payload.get("name") in ("write_file", "edit_file")
        ]
        print("files written or edited:", written)

        print(f"last {last_n} tool calls and their results:")
        for e in calls[-last_n:]:
            args = e.payload.get("args") or {}
            what = args.get("file_path") or args.get("command") or args.get("code") or ""
            print(f"  -> {e.payload.get('name')}: {short(what, 200)}")
            r = results.get(e.payload.get("id"))
            if r is not None:
                status = r.payload.get("status")
                print(f"     <- [{status or 'ok'}] {short(r.payload.get('content'), 400)}")

        ws = s.store.get(STORE_WORKSPACE)
        if ws and Path(ws).exists():
            print("workspace:", sorted(p.name for p in Path(ws).iterdir()))
        else:
            print("workspace: (no longer on disk)")

        replies = [e for e in events if e.kind == schema.MESSAGE_ASSISTANT]
        final = (s.output.completion if s.output else "") or (
            replies[-1].payload.get("content") if replies else ""
        )
        print("last assistant text (end):")
        print(str(final or "(none)")[-800:])
