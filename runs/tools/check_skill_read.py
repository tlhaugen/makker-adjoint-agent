"""Count, per sample, how often a phrase from each skill version appears in the trace."""
import glob, sys
from inspect_ai.log import read_eval_log

PHRASES = {"long": "Recommended workflow", "short": "say clearly that the well indices are held fixed"}
for path in sorted(glob.glob(sys.argv[1])):
    log = read_eval_log(path)
    for s in log.samples or []:
        text = s.model_dump_json()
        hits = {k: text.count(v) for k, v in PHRASES.items()}
        print(f"{path.split('/')[-2]:6s} {log.eval.task:28s} epoch {s.epoch}  {hits}")
