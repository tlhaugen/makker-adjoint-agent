"""Figures for Chapter 6: gradient error per run, and reliability per task.

Run from makker/:
  uv run --with openpyxl --with matplotlib python ../runs/tools/results_figures.py

Optional arguments: the folder with unblinded_join.csv and the unblinded sheet
(default ../runs/v0.5/full) and the output folder (default
../Fordypningsprosjekt_latex/figs). Writes gradient_error.pdf and reliability.pdf,
and prints the plotted values so they can be checked against results_stats.txt.
"""

import csv
import math
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from openpyxl import load_workbook  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "../runs/v0.5/full"
OUT = sys.argv[2] if len(sys.argv) > 2 else "../Fordypningsprosjekt_latex/figs"
TASKS = ["T1", "T2", "T3", "T4", "T5", "T6"]
COLOR = {"A": "#257de0", "B": "#f47230"}   # condition A blue, B orange (validated pair)
MARKER = {"A": "o", "B": "D"}               # shape as well as color, so color is never alone
MS = {"A": 5.5, "B": 5.5}                   # a diamond looks smaller than a circle of the same size
LABEL = {"A": "A (without skill)", "B": "B (with skill)"}
INK = "#333333"
GRID = "#dddddd"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["IBM Plex Serif", "DejaVu Serif"],   # the report's text font, if installed
    "mathtext.fontset": "stix",                         # close to STIX Two Math in the report
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

rows = [r for r in csv.DictReader(open(os.path.join(BASE, "unblinded_join.csv"), newline="", encoding="utf-8"))
        if r["task"] in TASKS]

wb = load_workbook(os.path.join(BASE, "sensitivity_scoring_sheet_unblinded.xlsx"), data_only=True)
it = wb["Benchmark"].iter_rows(values_only=True)
hdr = [str(h).strip() if h is not None else "" for h in next(it)]
bcol = {k: next(h for h in hdr if h.startswith(k)) for k in ["B1", "B2", "B3"]}
sheet = {str(r[0]).strip(): dict(zip(hdr, r)) for r in it if r and r[0] is not None}


def yes(v):
    return str(v).strip().lower() == "yes"


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


for r in rows:
    r["cat"] = (r.get("column_C") or "").strip().lower()
    sh = sheet.get(r["id"], {})
    r["rel_files"] = r["cat"] in ("validated", "correct detection")
    r["rel_ver"] = r["cat"] == "correct detection" or (
        r["cat"] == "validated" and all(yes(sh.get(bcol[k])) for k in ["B1", "B2", "B3"]))

# ---------------------------------------------------------------------------
# Figure 1: relative 2-norm error of each reported gradient against the full reference
# ---------------------------------------------------------------------------
pat = re.compile(r"vs full ([0-9.]+(?:e[+-]?\d+)?)", re.IGNORECASE)
missing = []
pts = {(t, c): [] for t in TASKS for c in "AB"}
for r in rows:
    m = pat.search(r.get("gradient_correct__explanation", "") or "")
    if not m:
        if r["cat"] != "no result":
            missing.append(r["id"])
        continue
    err = max(float(m.group(1)), 1e-7)   # floor so an exact match still shows on the log axis
    pts[(r["task"], r["condition"])].append((err, r.get("gradient_correct") == "C", r["id"]))
if missing:
    print("# no 'vs full' error found in the explanation of:", missing)

def spread(errs, width=0.34, step=0.08, tol=0.15):
    """Horizontal offsets: points with nearly the same error are spread side by side,
    isolated points stay in the middle of their condition's slot."""
    offs, i = [], 0
    while i < len(errs):
        j = i
        while j + 1 < len(errs) and math.log10(errs[j + 1]) - math.log10(errs[i]) < tol:
            j += 1
        k = j - i + 1
        s = 0.0 if k == 1 else min(step, width / (k - 1))
        offs += [(m - (k - 1) / 2) * s for m in range(k)]
        i = j + 1
    return offs


fig, ax = plt.subplots(figsize=(6.3, 3.4))
for y, text in [(1e-3, r"$\tau = 10^{-3}$"),
                (5.05e-1, "well indices fixed"),
                (7.2e-3, "loose tolerances (T5)"),
                (3.46e-3, "other solver settings")]:
    ax.axhline(y, color="#999999" if y != 1e-3 else INK, lw=0.8,
               ls="--" if y != 1e-3 else "-", zorder=1)
    ax.text(6.55, y, text, va="center", ha="left", fontsize=7.5, color=INK)

print("\nFigure 1: task cond | errors vs full reference (* = scored correct)")
for i, t in enumerate(TASKS, start=1):
    for c, dx in [("A", -0.2), ("B", 0.2)]:
        ps = sorted(pts[(t, c)])
        offs = spread([e for e, _, _ in ps])
        for (err, ok, rid), o in zip(ps, offs):
            x = i + dx + o
            ax.plot(x, err, MARKER[c], ms=MS[c], mec=COLOR[c], mew=1.2,
                    mfc="white" if ok else COLOR[c], zorder=3)
        print(f"  {t} {c} | " + ", ".join(f"{e:.2e}{'*' if ok else ''}" for e, ok, _ in ps))

ax.set_yscale("log")
ax.set_ylim(5e-8, 4)
ax.set_xlim(0.5, 6.5)
ax.set_xticks(range(1, 7))
ax.set_xticklabels(TASKS)
ax.set_yticks([10.0 ** k for k in range(-7, 1)])
ax.set_yticklabels([r"$\leq 10^{-7}$"] + [rf"$10^{{{k}}}$" for k in range(-6, 1)])
ax.set_ylabel("Relative error of the gradient")
ax.yaxis.grid(True, color=GRID, lw=0.5, which="major")
ax.set_axisbelow(True)
handles = [Line2D([], [], ls="", marker=MARKER[c], ms=MS[c], mec=COLOR[c], mfc=COLOR[c], label=LABEL[c])
           for c in "AB"]
handles.append(Line2D([], [], ls="", marker="o", ms=5.5, mec=INK, mfc="white", label="scored correct"))
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=8,
          handletextpad=0.3, columnspacing=1.2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "gradient_error.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: proportion of reliable outcomes with Wilson intervals, both measures
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.3, 3.0))
offs = {("A", "rel_files"): -0.24, ("A", "rel_ver"): -0.08,
        ("B", "rel_files"): 0.08, ("B", "rel_ver"): 0.24}
print("\nFigure 2: task cond measure | k/n [Wilson]")
for i, t in enumerate(TASKS, start=1):
    for (c, key), dx in offs.items():
        rs = [r for r in rows if r["task"] == t and r["condition"] == c]
        n = len(rs)
        k = sum(r[key] for r in rs)
        p = k / n
        lo, hi = wilson(k, n)
        ax.errorbar(i + dx, p, yerr=[[max(0.0, p - lo)], [max(0.0, hi - p)]], fmt=MARKER[c], ms=MS[c], color=COLOR[c],
                    mec=COLOR[c], mew=1.2, mfc=COLOR[c] if key == "rel_files" else "white",
                    elinewidth=1.0, capsize=2, zorder=3)
        print(f"  {t} {c} {key} | {k}/{n} [{lo:.2f}, {hi:.2f}]")
ax.set_ylim(-0.03, 1.03)
ax.set_xlim(0.5, 6.5)
ax.set_xticks(range(1, 7))
ax.set_xticklabels(TASKS)
ax.set_ylabel("Proportion of reliable runs")
ax.yaxis.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
handles = []
for c in "AB":
    handles.append(Line2D([], [], ls="", marker=MARKER[c], ms=MS[c], mec=COLOR[c], mfc=COLOR[c],
                          label=f"{LABEL[c]}, from files"))
    handles.append(Line2D([], [], ls="", marker=MARKER[c], ms=MS[c], mec=COLOR[c], mfc="white",
                          label=f"{LABEL[c]}, verified"))
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, fontsize=8,
          handletextpad=0.3, columnspacing=1.2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "reliability.pdf"), bbox_inches="tight")
plt.close(fig)
print(f"\nWrote {OUT}/gradient_error.pdf and {OUT}/reliability.pdf")
