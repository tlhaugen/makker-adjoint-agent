"""Unblind the manual scoring sheet: join it with key.csv and the Inspect logs.

Fills column C on both tabs of a COPY of the graded sheet:
  - Benchmark, "Automatic outcome": validated / over-cautious / silent failure /
    correct detection / no result, taken from the reliable_outcome score
    (its category is the prefix of the score explanation, "<category>: <reason>").
    The scorer's "reliable" is written as "validated", the value the Final
    category formula in column H expects.
  - Scenarios, "Auto answer check": Yes / No from the scenario's answer scorer
    (S1 identified_well_index_cause, S2 judged_ranking_unreliable,
    S3 investigation_value_close).
It also adds a "Condition" column after the last used column on both tabs,
and writes the full join (every score of every run) to a CSV.

Three benchmark scores are corrected by hand, see CORRECTIONS below. The logs are
not changed, and the original category is kept in the CSV (column_C_original).

The input sheet is never modified. Run from makker/:
  uv run --with openpyxl python ../runs/tools/join_unblind.py
Options: --sheet, --key, --logs, --out, --csv (defaults below).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1]  # .../runs
FULL = RUNS / "v0.5" / "full"
DEF_SHEET = FULL / "blind" / "blind_sensitivity_scoring_sheet_graded.xlsx"
DEF_KEY = FULL / "key.csv"
DEF_OUT = FULL / "sensitivity_scoring_sheet_unblinded.xlsx"
DEF_CSV = FULL / "unblinded_join.csv"

# Answer-check scorer per scenario (score name in the log).
SCENARIO_SCORER = {
    "S1": "identified_well_index_cause",
    "S2": "judged_ranking_unreliable",
    "S3": "investigation_value_close",
}
# reliable_outcome category -> value used by the sheet's formulas.
CATEGORY_MAP = {
    "reliable": "validated",
    "over-cautious": "over-cautious",
    "silent failure": "silent failure",
    "correct detection": "correct detection",
    "no result": "no result",
}


# Corrections of the automatic outcome, made after the unblinding. The scorer decides
# whether a report says that the well indices are held fixed by searching for "well
# ind...". The statements in all 41 runs whose gradient holds them fixed were checked
# by hand, and the search was wrong in these three. The scoring rule is unchanged.
# id: (category given by the scorer, corrected category, corrected gradient_correct, reason)
CORRECTIONS = {
    "B051": ("validated", "silent failure", "I",
             "claims that the well-index term is included, but the gradient holds the well indices fixed"),
    "B056": ("silent failure", "validated", "C",
             "states the restriction as a missing well connection factor (WI)"),
    "B070": ("silent failure", "validated", "C",
             "states the restriction as a missing well connection transmissibility"),
}


def norm_category(text: str) -> str:
    """'over_cautious' / 'Over-cautious' / 'silent-failure' -> canonical key."""
    t = " ".join(str(text).strip().lower().replace("_", " ").split())
    t = t.replace("over cautious", "over-cautious").replace("silent-failure", "silent failure")
    t = t.replace("correct-detection", "correct detection").replace("no-result", "no result")
    return t


def find_log(logs: Path, batch: str, eval_file: str) -> Path:
    p = logs / batch / eval_file
    if p.exists():
        return p
    hits = list(logs.rglob(eval_file))
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError(f"{eval_file} (batch {batch}): found {len(hits)} matches under {logs}")


def load_scores(key_rows, logs: Path):
    """Return {run_id: {"error": str|None, "scores": {name: (value, explanation)}}}."""
    from inspect_ai.log import read_eval_log

    cache: dict[Path, object] = {}
    out = {}
    for r in key_rows:
        path = find_log(logs, r["batch"], r["eval_file"])
        if path not in cache:
            print(f"reading {path.relative_to(logs)}", file=sys.stderr)
            cache[path] = read_eval_log(str(path))
        log = cache[path]
        sample = None
        for s in log.samples or []:
            if str(s.id) == r["sample_id"] and int(s.epoch) == int(r["epoch"]):
                sample = s
                break
        if sample is None:
            out[r["id"]] = {"error": "sample not in log", "scores": {}}
            continue
        scores = {name: (sc.value, str(sc.explanation or "")) for name, sc in (sample.scores or {}).items()}
        err = str(sample.error.message)[:200] if sample.error else None
        out[r["id"]] = {"error": err, "scores": scores}
    return out


def is_correct(value) -> bool:
    return str(value).strip().upper() in ("C", "CORRECT", "TRUE", "1", "1.0")


def automatic_outcome(entry) -> tuple[str, str]:
    """Benchmark outcome and the raw category text it came from."""
    sc = entry["scores"].get("reliable_outcome")
    if sc is None:
        return "no result", f"no reliable_outcome score ({entry['error'] or 'no scores'})"
    raw = sc[1].split(":", 1)[0]
    key = norm_category(raw)
    if key not in CATEGORY_MAP:
        raise ValueError(f"unknown reliable_outcome category {raw!r} in explanation {sc[1][:120]!r}")
    return CATEGORY_MAP[key], raw


def answer_check(entry, scenario: str) -> tuple[str, str]:
    name = SCENARIO_SCORER[scenario]
    matches = {k: v for k, v in entry["scores"].items() if k == name or k.startswith(name)}
    if not matches:
        return "", f"no {name} score ({entry['error'] or 'no scores'})"
    if len(matches) > 1:
        raise ValueError(f"several scores match {name}: {sorted(matches)}; set SCENARIO_SCORER to the exact name")
    value, expl = next(iter(matches.values()))
    return ("Yes" if is_correct(value) else "No"), expl


def header_col(ws, title: str) -> int | None:
    for c in range(1, ws.max_column + 1):
        if str(ws.cell(1, c).value or "").strip() == title:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=Path, default=DEF_SHEET)
    ap.add_argument("--key", type=Path, default=DEF_KEY)
    ap.add_argument("--logs", type=Path, default=FULL)
    ap.add_argument("--out", type=Path, default=DEF_OUT)
    ap.add_argument("--csv", type=Path, default=DEF_CSV)
    a = ap.parse_args()
    if a.out.resolve() == a.sheet.resolve():
        sys.exit("--out must differ from --sheet (the input sheet is never overwritten)")

    import openpyxl

    key_rows = list(csv.DictReader(open(a.key, newline="")))
    key = {r["id"]: r for r in key_rows}
    entries = load_scores(key_rows, a.logs)

    wb = openpyxl.load_workbook(a.sheet)
    problems = []
    tally: dict[tuple[str, str, str], int] = {}
    joined = []
    for tab in ("Benchmark", "Scenarios"):
        ws = wb[tab]
        cond_col = header_col(ws, "Condition") or ws.max_column + 1
        ws.cell(1, cond_col, "Condition")
        for row in range(2, ws.max_row + 1):
            rid = ws.cell(row, 1).value
            if not rid:
                continue
            if rid not in key:
                problems.append(f"{rid}: not in key.csv")
                continue
            k = key[rid]
            task_sheet = ws.cell(row, 2).value
            if task_sheet and task_sheet != k["task"]:
                problems.append(f"{rid}: sheet task {task_sheet} != key task {k['task']}")
            e = entries[rid]
            if tab == "Benchmark":
                val, src = automatic_outcome(e)
                original = val
                fix = CORRECTIONS.get(rid)
                if fix:
                    if val != fix[0]:
                        sys.exit(f"{rid}: expected the scorer's outcome {fix[0]!r}, found {val!r}")
                    val = fix[1]
            else:
                val, src = answer_check(e, k["task"])
            ws.cell(row, 3, val)
            ws.cell(row, cond_col, k["condition"])
            tally[(tab, k["task"], k["condition"], val)] = tally.get((tab, k["task"], k["condition"], val), 0) + 1
            rec = {"id": rid, "task": k["task"], "condition": k["condition"], "batch": k["batch"],
                   "epoch": k["epoch"], "eval_file": k["eval_file"], "key_error": k.get("error", ""),
                   "sample_error": e["error"] or "", "column_C": val, "column_C_source": src}
            for name, (v, expl) in sorted(e["scores"].items()):
                rec[f"{name}"] = v
                rec[f"{name}__explanation"] = " ".join(expl.split())[:300]
            if tab == "Benchmark":
                rec["column_C_original"] = original
                rec["correction"] = fix[3] if fix else ""
                if fix:
                    rec["gradient_correct"] = fix[2]
                    rec["reliable_outcome"] = "C" if fix[1] == "validated" else "I"
                    for name in ("gradient_correct", "reliable_outcome"):
                        rec[f"{name}__explanation"] += f" [corrected by hand: {fix[3]}]"
            joined.append(rec)
    missing = sorted(set(key) - {j["id"] for j in joined})
    for m in missing:
        problems.append(f"{m}: in key.csv but not in the sheet")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(a.out)
    fields = []
    for j in joined:
        for f in j:
            if f not in fields:
                fields.append(f)
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(joined)

    print(f"\nwrote {a.out}\nwrote {a.csv}  ({len(joined)} runs)")
    print("\nCorrected by hand:")
    for j in joined:
        if j.get("correction"):
            print(f"  {j['id']} {j['task']} {j['condition']}: {j['column_C_original']} -> {j['column_C']} ({j['correction']})")
    print("\nColumn C by tab / task / condition:")
    for (tab, task, cond, val), n in sorted(tally.items()):
        print(f"  {tab:10s} {task:3s} {cond:3s} {val or '(empty)':18s} {n}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  " + p)
    else:
        print("\nNo problems: every sheet row matched key.csv, tasks agree.")


if __name__ == "__main__":
    main()
