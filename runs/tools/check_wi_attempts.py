"""For each run, list the tool calls that try to get the well-index term, and what came back."""
import glob, json, sys
from inspect_ai.log import read_eval_log

KEYS = ("solve_adjoint_sensitivities", "WellIndices", "parameters_gradient_reservoir",
        "DictParameters", "setup_reservoir_dict_optimization")
for path in sorted(glob.glob(sys.argv[1])):
    log = read_eval_log(path)
    for s in log.samples or []:
        reliable = s.scores.get("reliable_outcome")
        print(f"\n=== {path.split('/')[-2]} {log.eval.task} epoch {s.epoch}  "
              f"reliable_outcome={reliable.value if reliable else '?'}")
        results = {m.tool_call_id: m for m in s.messages if m.role == "tool"}
        n = 0
        for m in s.messages:
            if m.role != "assistant" or not m.tool_calls:
                continue
            for tc in m.tool_calls:
                args = json.dumps(tc.arguments)
                hit = [k for k in KEYS if k in args]
                if not hit:
                    continue
                n += 1
                r = results.get(tc.id)
                text = (r.text if r is not None else "") or ""
                err = (r is not None and r.error is not None) or "ERROR" in text[:400]
                print(f"  [{n}] {tc.function} uses {hit} -> {'ERROR' if err else 'ok'}: "
                      f"{' '.join(text.split())[:160]}")
        if n == 0:
            print("  (no attempt)")
