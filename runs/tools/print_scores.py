"""Print every score (value and explanation) for each sample in the given Inspect logs."""
import glob, sys
from inspect_ai.log import read_eval_log

for path in sorted(glob.glob(sys.argv[1])):
    log = read_eval_log(path)
    for s in log.samples or []:
        err = f"  ERROR: {str(s.error.message)[:80]}" if s.error else ""
        print(f"\n=== {path.split('/')[-2]} {log.eval.task} epoch {s.epoch}{err}")
        for name, sc in (s.scores or {}).items():
            expl = " ".join(str(sc.explanation or "").split())[:220]
            print(f"  {name}: {sc.value} | {expl}")
