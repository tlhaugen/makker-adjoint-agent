"""Time, token and outcome summary per log folder, model and task.

Run from makker/, for example:
  uv run python ../runs/tools/pilot_costs.py "../runs/v0.5/pilot/**/*.eval" "../runs/v0.5/skillsel2/**/*.eval"

One line per (folder, model, task). The folder is what tells the conditions or
skill versions apart, so map it to A/B or long/short yourself.
"""

import glob
import os
import statistics
import sys
from collections import Counter, defaultdict

from inspect_ai.log import read_eval_log, read_eval_log_sample_summaries


def usage_totals(model_usage):
    tot = Counter()
    for u in (model_usage or {}).values():
        for f in ("total_tokens", "input_tokens", "output_tokens",
                  "input_tokens_cache_read", "reasoning_tokens"):
            v = getattr(u, f, None)
            if v:
                tot[f] += v
    return tot


def category(scores):
    s = (scores or {}).get("reliable_outcome")
    if s is None:
        return "no score"
    expl = (s.explanation or "").strip()
    return expl.split(":", 1)[0].strip() if ":" in expl else str(s.value)


def fmt(xs, scale=1.0, nd=1):
    xs = [x / scale for x in xs if x is not None]
    if not xs:
        return "-"
    return f"{statistics.mean(xs):.{nd}f} [{min(xs):.{nd}f}-{max(xs):.{nd}f}]"


groups = defaultdict(list)
files = sorted({p for g in sys.argv[1:] for p in glob.glob(g, recursive=True)})
for path in files:
    h = read_eval_log(path, header_only=True)
    key = (os.path.relpath(os.path.dirname(path)), h.eval.model, h.eval.task)
    try:
        summaries = read_eval_log_sample_summaries(path)
    except Exception as e:
        print(f"# could not read samples of {path}: {e}")
        continue
    for s in summaries:
        groups[key].append(s)

print("folder | model | task | n | outcomes | limit/error | working min | "
      "total min | total tokens M | cache-read M | output k | tool calls")
for (folder, model, task), ss in sorted(groups.items()):
    cats = Counter(category(s.scores) for s in ss)
    lim = sum(1 for s in ss if getattr(s, "limit", None))
    err = sum(1 for s in ss if getattr(s, "error", None))
    use = [usage_totals(s.model_usage) for s in ss]
    tc = []
    for s in ss:
        sc = (s.scores or {}).get("tool_call_count")
        try:
            tc.append(float(sc.value) if sc is not None else None)
        except (TypeError, ValueError):
            tc.append(None)
    print(" | ".join([
        folder, model.split("/")[-1], task, str(len(ss)),
        ", ".join(f"{k} {v}" for k, v in sorted(cats.items())),
        f"{lim}/{err}",
        fmt([getattr(s, "working_time", None) for s in ss], 60),
        fmt([getattr(s, "total_time", None) for s in ss], 60),
        fmt([u["total_tokens"] for u in use], 1e6, 2),
        fmt([u["input_tokens_cache_read"] for u in use], 1e6, 2),
        fmt([u["output_tokens"] for u in use], 1e3, 0),
        fmt(tc, 1, 0),
    ]))