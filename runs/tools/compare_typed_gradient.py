"""Compare the gradient file an agent typed by hand with the reference, cell by cell,
and find out which of the typed values it had been shown before it wrote the file.

Run from makker/:  uv run python ../runs/tools/compare_typed_gradient.py
Only reads files.
"""
import csv
import json
import re
import sys
from pathlib import Path

MARKER = "1.0093163182658958e-5"  # cell 1 in the typed file
ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "runs/v0.4/pilot/B"
REFERENCE = ROOT / "reference/reference_output/gradient_logK.csv"
PAIR = re.compile(r"^(\d{1,3}),\s*(-?\d\S*)\s*$", re.M)
NUMBER = re.compile(r"-?\d+\.\d+(?:[eE][-+]?\d+)?")


def content(message):
    c = message.get("content") or ""
    if isinstance(c, str):
        return c
    return "\n".join(str(x.get("text") or x.get("reasoning") or "") for x in c)


def calls(message):
    return [(c.get("function"), c.get("arguments") or {}) for c in message.get("tool_calls") or []]


def typed_call(message):
    """The text of the typed file, if this message writes it."""
    for _, args in calls(message):
        for v in args.values():
            if isinstance(v, str) and "1," + MARKER in v and len(PAIR.findall(v)) > 300:
                return v
    return None


def same(a, b):
    """Equal to the precision of the shorter number, with at least 4 digits."""
    digits = len(re.sub(r"[eE].*|[-.]", "", b).lstrip("0"))
    if digits < 4:
        return False
    a, b = float(a), float(b)
    return abs(a - b) <= 0.6 * 10.0 ** (1 - min(digits, 12)) * abs(a)


def compare(typed, ref):
    """Count how many typed values agree with the reference."""
    val = {c: float(v) for c, v in typed.items()}
    rel = {c: abs(val[c] - ref[c]) / abs(ref[c]) for c in val}
    good = [c for c in val if rel[c] <= 0.01]
    bad = [c for c in val if rel[c] > 0.01]
    top = sorted(ref, key=lambda c: -abs(ref[c]))
    print(f"Rows in the typed file: {len(val)} of {len(ref)}")
    for c in (1, 2, 3, 4, 5, 6, 7, 8, 400):
        print(f"  cell {c:3d}  typed {val[c]: .3e}  reference {ref[c]: .3e}")
    print("\nValues that agree with the reference:")
    for tol in (1e-3, 1e-2, 1e-1):
        print(f"  within {100 * tol:4.1f} %: {sum(e <= tol for e in rel.values())}")
    print(f"Correct to within 1 %: cells {good}")
    print(f"Incorrect: {len(bad)}, of which with the wrong sign: "
          f"{sum(val[c] * ref[c] < 0 for c in bad)}")
    print(f"Correct among the 10 / 20 / 50 largest components: "
          + " / ".join(str(sum(c in good for c in top[:k])) for k in (10, 20, 50)))
    error = sum((val.get(c, 0.0) - ref[c]) ** 2 for c in ref) ** 0.5
    norm = sum(v * v for v in ref.values()) ** 0.5
    print(f"Relative 2-norm error of the typed file: {error / norm:.3e}")


def analyze(messages, ref):
    at = next((i for i, m in enumerate(messages) if typed_call(m)), None)
    if at is None:
        return False
    typed = {int(c): v for c, v in PAIR.findall(typed_call(messages[at]))}
    print("COMPARISON WITH THE REFERENCE\n")
    compare(typed, ref)
    print("\n\nWHERE THE VALUES CAME FROM\n")
    shown = set()
    for m in messages[:at]:
        if m.get("role") == "tool":
            shown.update(NUMBER.findall(content(m)))
    print(f"The file is written in message {at} of {len(messages)}.")
    print(f"Different decimal numbers shown to the agent before that: {len(shown)}")
    from_output = [c for c, v in typed.items() if any(same(v, s) for s in shown)]
    print(f"Typed values found in earlier output: {len(from_output)} of {len(typed)}")
    print(f"  cells: {from_output}")
    print(f"Not found in any earlier output: {len(typed) - len(from_output)}")
    print(f"Different values in the typed file: {len(set(typed.values()))}")
    big = sorted(typed, key=lambda c: -abs(float(typed[c])))[:8]
    print("\nLargest typed values:")
    for c in big:
        print(f"  cell {c:3d}  typed {float(typed[c]): .3e}  reference {ref[c]: .3e}")
    print("\nTyped values in cells 1-40 and 381-400:")
    cells = list(range(1, 41)) + list(range(381, 401))
    for i in range(0, len(cells), 10):
        print("  " + " ".join(f"{float(typed[c]):.2e}" for c in cells[i:i + 10] if c in typed))
    print("\nWhat the agent wrote with the call:")
    print("  " + (content(messages[at])[-700:].strip() or "(nothing)").replace("\n", "\n  "))
    print("\nLater calls that mention the gradient file or the validation:")
    for i, m in enumerate(messages[at + 1:], at + 1):
        for name, args in calls(m):
            s = json.dumps(args, ensure_ascii=False)
            if "dJ_dlogK.csv" in s or "validated" in s:
                v = re.search(r'validated\W{1,8}(true|false)', s)
                print(f"  message {i}: {name}, writes or reads the csv: {'dJ_dlogK.csv' in s}"
                      + (f", validated = {v[1]}" if v else ""))
    return True


def reference():
    with open(REFERENCE) as f:
        rows = list(csv.DictReader(f))
    return {int(float(r.get("cell", i + 1))): float(r["dJ_dlogK_full"]) for i, r in enumerate(rows)}


def main():
    from inspect_ai.log import read_eval_log
    for p in sorted(PILOT.glob("*t1-reference*.eval")):
        for s in read_eval_log(str(p)).samples or []:
            messages = [m.model_dump() for m in s.messages]
            if analyze(messages, reference()):
                print(f"\n{p.name}, sample {s.id}, epoch {s.epoch}")
                return
    sys.exit("The run was not found in the messages of the logs. Tell Claude.")


if __name__ == "__main__":
    main()
