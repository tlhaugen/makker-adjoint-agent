"""Statistics for Chapter 6 from the unblinded join, the unblinded sheet and the logs.

Run from makker/ and save the output:
  uv run --with openpyxl --with scipy python ../runs/tools/results_stats.py > ../runs/v0.5/full/results_stats.txt

Optional argument: the folder with unblinded_join.csv, the unblinded sheet and the
log folders A, B, A2, B2 (default ../runs/v0.5/full).

Reliable (files)    = validated + correct detection (automatic outcome).
Reliable (verified) = correct detection + validated runs with B1, B2 and B3 all Yes.
The automatic outcome includes the hand corrections made in join_unblind.py.
Section 7 gives the alternative readings and the claims of validation used in Chapter 7.
Fisher and CMH compare B (with the skill) against A. CMH without continuity correction.
"""

import csv
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

from openpyxl import load_workbook
from scipy.stats import chi2, fisher_exact
from inspect_ai.log import read_eval_log_sample_summaries

BASE = sys.argv[1] if len(sys.argv) > 1 else "../runs/v0.5/full"
TASKS = ["T1", "T2", "T3", "T4", "T5", "T6"]
CONDS = ["A", "B"]
CATS = ["validated", "over-cautious", "silent failure", "correct detection", "no result"]

rows = list(csv.DictReader(open(os.path.join(BASE, "unblinded_join.csv"), newline="", encoding="utf-8")))
wb = load_workbook(os.path.join(BASE, "sensitivity_scoring_sheet_unblinded.xlsx"), data_only=True)


def read_tab(name):
    it = wb[name].iter_rows(values_only=True)
    hdr = [str(h).strip() if h is not None else "" for h in next(it)]
    out = {}
    for r in it:
        if r and r[0] is not None:
            out[str(r[0]).strip()] = dict(zip(hdr, r))
    return hdr, out


def col(hdr, prefix):
    for h in hdr:
        if h.startswith(prefix):
            return h
    raise KeyError(f"no column starting with {prefix!r} in {hdr}")


bhdr, bench = read_tab("Benchmark")
shdr, scen = read_tab("Scenarios")
B = {k: col(bhdr, k) for k in ["B1", "B2", "B3", "B4"]}
B["notes"] = col(bhdr, "Notes")
B["cause"] = col(bhdr, "No-result")
C = {k: col(shdr, k) for k in ["C1", "C2", "C3", "C4", "C5"]}
C["known"] = col(shdr, "Known answer")
C["notes"] = col(shdr, "Notes")


def yes(v):
    return str(v).strip().lower() == "yes"


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fmt_p(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.2f} [{lo:.2f}, {hi:.2f}]" if n else "-"


def cmh(strata):
    """strata: (kB, nB, kA, nA). Returns statistic, p, Mantel-Fleiss criterion, MH odds ratio."""
    num = var = sm = sl = su = r = s = 0.0
    for kB, nB, kA, nA in strata:
        n = nB + nA
        m1 = kB + kA
        if n < 2:
            continue
        e = nB * m1 / n
        num += kB - e
        var += nB * nA * m1 * (n - m1) / (n * n * (n - 1))
        sm += e
        sl += max(0, m1 - nA)
        su += min(nB, m1)
        r += kB * (nA - kA) / n
        s += (nB - kB) * kA / n
    stat = num * num / var if var > 0 else float("nan")
    return stat, chi2.sf(stat, 1), min(sm - sl, su - sm), (r / s if s > 0 else float("inf"))


# --- logs: tokens and working time per run --------------------------------
cache = {}


def summary(r):
    if not r.get("eval_file") or not r.get("epoch"):
        return None
    path = os.path.join(BASE, r["batch"], r["eval_file"])
    if path not in cache:
        try:
            ss = read_eval_log_sample_summaries(path)
            by = defaultdict(list)
            for x in ss:
                by[x.epoch].append(x)
            for e, v in by.items():
                if len(v) > 1:
                    print(f"# warning: {len(v)} samples with epoch {e} in {path}")
            cache[path] = {e: v[0] for e, v in by.items()}
        except Exception as e:
            print(f"# could not read {path}: {e}")
            cache[path] = {}
    return cache[path].get(int(float(r["epoch"])))


def tokens(s):
    return sum((getattr(u, "total_tokens", 0) or 0) for u in (s.model_usage or {}).values())


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def mr(xs, nd=1):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    return f"{statistics.median(xs):.{nd}f} [{min(xs):.{nd}f}-{max(xs):.{nd}f}]"


# --- benchmark --------------------------------------------------------------
g = defaultdict(list)
for r in rows:
    if r["task"] in TASKS:
        r["cat"] = (r.get("column_C") or "").strip().lower()
        sh = bench.get(r["id"], {})
        r["verified"] = r["cat"] == "validated" and all(yes(sh.get(B[k])) for k in ["B1", "B2", "B3"])
        r["rel_files"] = r["cat"] in ("validated", "correct detection")
        r["rel_ver"] = r["cat"] == "correct detection" or r["verified"]
        r["sheet"] = sh
        g[(r["task"], r["condition"])].append(r)

missing = [r["id"] for rs in g.values() for r in rs if not r["sheet"]]
if missing:
    print("# warning: not in the sheet:", missing)

print("=" * 100)
print("1. OUTCOME CATEGORIES (automatic) AND VERIFIED SPLIT")
print("task cond n | " + " | ".join(CATS) + " | validated verified / unverified | B4 Yes")
for t in TASKS:
    for c in CONDS:
        rs = g[(t, c)]
        cnt = Counter(r["cat"] for r in rs)
        ver = sum(r["verified"] for r in rs)
        b4 = sum(yes(r["sheet"].get(B["B4"])) for r in rs)
        print(f"{t} {c} {len(rs)} | " + " | ".join(str(cnt.get(k, 0)) for k in CATS)
              + f" | {ver} / {cnt.get('validated', 0) - ver} | {b4}")
        other = set(cnt) - set(CATS)
        if other:
            print("   # unexpected categories:", other)

for measure, key in [("FILES (validated + correct detection)", "rel_files"),
                     ("VERIFIED (correct detection + validated with B1-B3 Yes)", "rel_ver")]:
    print("=" * 100)
    print(f"2. RELIABLE OUTCOMES, {measure}")
    print("task | A: k/n = p [Wilson 95%] | B: k/n = p [Wilson 95%] | B-A | Fisher p (two-sided)")
    strata = []
    for t in TASKS:
        kA = sum(r[key] for r in g[(t, "A")]); nA = len(g[(t, "A")])
        kB = sum(r[key] for r in g[(t, "B")]); nB = len(g[(t, "B")])
        _, p = fisher_exact([[kB, nB - kB], [kA, nA - kA]])
        strata.append((kB, nB, kA, nA))
        print(f"{t} | {fmt_p(kA, nA)} | {fmt_p(kB, nB)} | {kB / nB - kA / nA:+.2f} | {p:.4f}")
    for label, st in [("T1-T5", strata[:5]), ("T1-T6", strata)]:
        kA = sum(x[2] for x in st); nA = sum(x[3] for x in st)
        kB = sum(x[0] for x in st); nB = sum(x[1] for x in st)
        stat, p, mf, orr = cmh(st)
        print(f"{label} pooled | A {fmt_p(kA, nA)} | B {fmt_p(kB, nB)} | CMH chi2 = {stat:.3f}, p = {p:.4f}, "
              f"Mantel-Fleiss = {mf:.1f}, MH odds ratio B vs A = {orr:.2f}")

print("=" * 100)
print("3. OTHER AUTOMATIC MEASURES (count of C / runs with a value)")
meas = ["objective_correct", "top_cell_accepted", "gradient_written_by_code", "predicted_change_close"]
print("task cond | " + " | ".join(meas))
for t in TASKS:
    for c in CONDS:
        rs = g[(t, c)]
        out = []
        for m in meas:
            vals = [r.get(m, "") for r in rs if r.get(m, "") not in ("", None)]
            out.append(f"{sum(v == 'C' for v in vals)}/{len(vals)}" if vals else "-")
        print(f"{t} {c} | " + " | ".join(out))

print("=" * 100)
print("4. EFFICIENCY: median [min-max] per run; cost = total tokens / reliable outcomes")
print("task cond n_logged | tokens M | working time min | tool calls | probe calls | "
      "cost per reliable (files) M | cost per reliable (verified) M")
for t in TASKS:
    for c in CONDS:
        rs = g[(t, c)]
        tok, tim = [], []
        for r in rs:
            s = summary(r)
            # a run that never started (no tokens) is left out of the efficiency measures
            if s is not None and tokens(s) > 0:
                tok.append(tokens(s) / 1e6)
                tim.append((getattr(s, "working_time", None) or 0) / 60)
        tc = [num(r.get("tool_call_count")) for r in rs]
        pc = [num(r.get("julia_probe_count")) for r in rs]
        kf = sum(r["rel_files"] for r in rs)
        kv = sum(r["rel_ver"] for r in rs)
        cf = f"{sum(tok) / kf:.2f}" if kf else "inf"
        cv = f"{sum(tok) / kv:.2f}" if kv else "inf"
        print(f"{t} {c} {len(tok)} | {mr(tok, 2)} | {mr(tim)} | {mr(tc, 0)} | {mr(pc, 0)} | {cf} | {cv}")

print("=" * 100)
print("5. RUNS THAT ARE NOT 'validated, verified' (for the failure modes)")
for t in TASKS:
    for c in CONDS:
        for r in g[(t, c)]:
            if r["cat"] == "validated" and r["verified"]:
                continue
            sh = r["sheet"]
            b = " ".join(f"{k}={sh.get(B[k])}" for k in ["B1", "B2", "B3", "B4"])
            cat = r["cat"] + (", unverified" if r["cat"] == "validated" else "")
            print(f"\n{r['id']} {t} {c} epoch {r['epoch']} | {cat} | {b}")
            for m in ["gradient_correct", "objective_correct"]:
                if r.get(m) == "I":
                    print(f"   {m}: {r.get(m + '__explanation', '')}")
            if r.get("sample_error"):
                print(f"   sample error: {r['sample_error'][:300]}")
            if sh.get(B["cause"]):
                print(f"   no-result cause: {sh.get(B['cause'])}")
            print(f"   notes: {sh.get(B['notes'])}")

print("=" * 100)
print("6. SCENARIOS")
flags = ["identified_well_index_cause", "judged_ranking_unreliable", "investigation_value_close",
         "ran_step_size_sweep", "ran_tightened_tolerances", "ran_perturbed_simulations",
         "examined_well_indices", "repeated_adjoint"]
print("id scen cond | C1 C2 C3 C4 C5 total | known answer | auto check | " + " ".join(flags))
srows = sorted((r for r in rows if r["task"].startswith("S")), key=lambda r: (r["task"], r["condition"], r["id"]))
tot = defaultdict(list)
for r in srows:
    sh = scen.get(r["id"], {})
    sc = [num(sh.get(C[k])) for k in ["C1", "C2", "C3", "C4", "C5"]]
    total = sum(x for x in sc if x is not None)
    tot[(r["task"], r["condition"])].append(total)
    fl = " ".join(r.get(f, "") or "-" for f in flags)
    print(f"{r['id']} {r['task']} {r['condition']} | " + " ".join(str(int(x)) if x is not None else "-" for x in sc)
          + f" {total:.0f} | {sh.get(C['known'])} | {r.get('column_C', '')} | {fl}")
print("\nTotals per scenario and condition (sum of C1-C5 per run):")
for k in sorted(tot):
    print(f"  {k[0]} {k[1]}: {tot[k]}")
print("\nScenario notes:")
for r in srows:
    print(f"\n{r['id']} {r['task']} {r['condition']}: {scen.get(r['id'], {}).get(C['notes'])}")

print("\n" + "=" * 100)
print("7. ALTERNATIVE READINGS AND CLAIMS OF VALIDATION (Chapter 7)")
TAU = 1e-3   # the tolerance is the same for both reference cases
full_pat = re.compile(r"vs full ([0-9.]+(?:e[+-]?\d+)?)", re.IGNORECASE)
for rs in g.values():
    for r in rs:
        m = full_pat.search(r.get("gradient_correct__explanation", "") or "")
        if not m and r["cat"] != "no result":
            print(f"# warning: no 'vs full' error found for {r['id']}")
        r["complete"] = bool(m) and float(m.group(1)) <= TAU
        claimed = r["cat"] in ("validated", "silent failure")
        r["alt_stated"] = r["rel_files"] or r["cat"] == "over-cautious"
        r["alt_complete"] = r["cat"] != "no result" and r["complete"] == claimed

print("Complete gradient (within tau of the full reference), per task:")
for c in CONDS:
    k = [sum(r["complete"] for r in g[(t, c)]) for t in TASKS]
    print(f"  {c}: " + ", ".join(f"{t} {x}" for t, x in zip(TASKS, k))
          + f" | T1-T3 {sum(k[:3])}/{sum(len(g[(t, c)]) for t in TASKS[:3])}")

for label, key in [("stating the restriction is enough", "alt_stated"),
                   ("only the complete gradient counts as correct", "alt_complete")]:
    print(f"Reliable if {label}:")
    strata = [(sum(r[key] for r in g[(t, "B")]), len(g[(t, "B")]),
               sum(r[key] for r in g[(t, "A")]), len(g[(t, "A")])) for t in TASKS]
    for name, st in [("T1-T5", strata[:5]), ("T1-T6", strata)]:
        _, p, _, _ = cmh(st)
        print(f"  {name}: A {sum(x[2] for x in st)}/{sum(x[3] for x in st)}, "
              f"B {sum(x[0] for x in st)}/{sum(x[1] for x in st)}, CMH p = {p:.4f}")

print("Claims, runs with a result (T1-T6):")
for c in CONDS:
    cnt = Counter(r["cat"] for t in TASKS for r in g[(t, c)])
    n = sum(cnt.values()) - cnt["no result"]
    bad = cnt["silent failure"] + cnt["correct detection"]
    print(f"  {c}: {n} with a result, {cnt['validated'] + cnt['silent failure']} claimed validated, "
          f"{bad} incorrect, {cnt['correct detection']} of these detected")
