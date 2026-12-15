"""Blind export of the full runs for manual grading.

Writes one Markdown file per run to runs/v0.5/full/blind/ (open them in VS Code's
Markdown preview, Cmd+Shift+V), blind/tasks.csv with the task of each ID (safe to
open, for the Task column of the sheet), and the key to runs/v0.5/full/key.csv. Do not open
key.csv, the archive or the run folders until all runs are graded.

Each file has the task, how the run ended, grading aids (pointers into the trace,
not grades), the prompt, the final files, the final answer and the trace: every
tool call with its code and (shortened) output, the agent's messages, and its
reasoning folded away.

Blinding:
- The trace is read from Makker's own trace, so the system prompt (with the list
  of skills) and the run configuration are never exported.
- Every call that reads, lists or searches Makker's skill folders is removed, in
  both conditions, and calls are numbered after the removal.
- Every skill name of the form jutuldarcy-<name> is replaced by [skill], in both
  conditions, and the skill description is removed.
- The automatic scores, the known answer recorded in the trace, the tokens and
  the time used are left out.
- Runs of both conditions are shuffled under neutral IDs: B001... for T1-T6,
  S01... for S1-S3, matching the scoring sheet.

Requires the archive made by archive_runs.py (falls back to the original
locations if a run is not archived).

Usage (from makker/):
    uv run python ../runs/tools/export_blind.py           # refuses to overwrite an existing export
    uv run python ../runs/tools/export_blind.py --force   # new shuffle: only before grading has started

Regenerating after grading has started (same IDs, read from key.csv by the script):
    uv run python ../runs/tools/export_blind.py --reuse-key          # keeps every finite-difference line
    uv run python ../runs/tools/export_blind.py --reuse-key --full   # nothing is shortened

By default, a long tool output keeps its start and end, and every line in between
that looks like a finite-difference or gradient-check result (a number together
with words such as FD, error, rel, adjoint, cell, h =, dJ). With --full, no
output, code or reasoning is shortened.
"""

import csv
import json
import random
import re
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

from makker.eval.solver import STORE_TRACE_DB, STORE_WORKSPACE
from makker.trace import TraceLog, schema

FULL = Path("../runs/v0.5/full")
ARCHIVE = FULL / "archive"
OUT = FULL / "blind"
KEY = FULL / "key.csv"
BATCHES = {"A": "A", "B": "B", "A2": "A", "B2": "B"}
MAX_RESULT = 2500      # characters of a tool output shown before shortening
MAX_CODE = 12000       # characters of code shown before shortening
MAX_REASONING = 3000   # characters of a reasoning block
SKILL_PATH = re.compile(r"/skills(/|\b)|SKILL\.md", re.I)

# ---------------------------------------------------------------- redaction

REDACTIONS = [
    (re.compile(r"[^\s'\"`]*/skills/[^\s'\"`]*"), "[skill file]"),
    (re.compile(r"SKILL\.md", re.I), "[skill file]"),
    (re.compile(r"jutuldarcy-[a-z]+(?:-[a-z]+)*"), "[skill]"),
    (re.compile(r"\b(?:the\s+)?[\w-]*sensitiv\w*(?:[\s-]+\w+){0,2}?[\s-]+skills?\b", re.I), "[skill]"),
    (re.compile(r"\bskills?\s+(?:for|on|about|covering)\s+(?:[\w-]+\s+){0,2}?[\w-]*sensitiv\w*", re.I), "[skill]"),
    (re.compile(r"Compute, verify, and interpret parameter sensitivities[^\n\"']*"), "[skill description removed]"),
    (re.compile(r"(?:/private)?/var/folders/[^\s'\"]*?/makker-eval/[0-9a-f]{8}/workspace"), "workspace"),
    (re.compile(r"/Users/[^/\s]+/"), "~/"),
]


def redact(text) -> str:
    text = text if isinstance(text, str) else json.dumps(text, indent=1, default=str)
    for pattern, repl in REDACTIONS:
        text = pattern.sub(repl, text)
    return text


FULL_OUTPUT = False   # set by --full
FD_LINE = re.compile(
    r"\b(fd|finite|central|forward|backward|diff\w*|err\w*|rel\w*|adj\w*|grad\w*|perturb\w*|cell|"
    r"h\s*=|eps\w*|step|delta|ratio|agree\w*|match\w*|sensitiv\w*|J_?(plus|minus|p|m|pert)\w*)\b"
    r"|dJ|ΔJ|δ|ϵ|ε", re.I)
HAS_NUMBER = re.compile(r"\d\.\d|\d[eE][-+]?\d")


def shorten(text: str, n: int, keep_fd: bool = False) -> str:
    if FULL_OUTPUT or len(text) <= n:
        return text
    head, tail = int(n * 0.6), int(n * 0.35)
    # cut at line boundaries
    head_end = text.rfind("\n", 0, head) + 1 or head
    tail_start = text.find("\n", len(text) - tail) + 1 or len(text) - tail
    middle = text[head_end:tail_start]
    kept = [ln for ln in middle.splitlines() if keep_fd and FD_LINE.search(ln) and HAS_NUMBER.search(ln)]
    left_out = middle.count("\n") + 1 - len(kept)
    note = f"[... {left_out} lines left out"
    note += (f"; the {len(kept)} lines below are kept because they look like finite-difference or check results ...]"
             if kept else " ...]")
    parts = [text[:head_end].rstrip("\n"), "", note]
    if kept:
        parts += kept + ["[... end of kept lines ...]"]
    parts += ["", text[tail_start:]]
    return "\n".join(parts)


def fence(text: str, lang: str = "") -> str:
    return f"~~~~~{lang}\n{text.rstrip()}\n~~~~~"


# ---------------------------------------------------------------- loading


def task_label(name: str) -> str:
    m = re.search(r"(?<![a-z0-9])([ts])(\d)[-_]", name.lower() + "_")
    return f"{m.group(1).upper()}{m.group(2)}" if m else name


def archived(batch: str, task: str, epoch: int) -> Path:
    return ARCHIVE / batch / f"{task.replace('/', '_')}_e{epoch:02d}"


def load_events(sample, arch: Path):
    db = arch / "trace" / "trace.sqlite"
    if not db.exists():
        src = sample.store.get(STORE_TRACE_DB)
        db = Path(src) if src else None
    if not db or not db.exists():
        return None
    with TraceLog.open_readonly(db) as log:
        return list(log.iter_events())


def workspace_dir(sample, arch: Path):
    ws = arch / "workspace"
    if ws.exists():
        return ws
    src = sample.store.get(STORE_WORKSPACE)
    return Path(src) if src and Path(src).exists() else None


def is_skill_call(name: str, args: dict) -> bool:
    if name in ("read_file", "ls", "glob", "grep"):
        where = " ".join(str(args.get(k, "")) for k in ("file_path", "path", "pattern", "glob"))
        return bool(SKILL_PATH.search(where))
    if name == "execute":
        return bool(SKILL_PATH.search(str(args.get("command", ""))))
    if name in ("run_julia", "plot_julia"):
        code = str(args.get("code", ""))
        return bool(re.search(r"SKILL\.md", code))
    return False


# ---------------------------------------------------------------- grading aids

FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?\d+[eE][-+]?\d+")
SIM = re.compile(r"\bsimulate_reservoir\s*\(|\bsimulate\s*\(|\brun_case\s*\(")
BUILD = re.compile(r"\b(setup_reservoir_model|reservoir_domain|JutulCase|setup_reservoir_dict_optimization)\s*\(|\b\w*(?:build|setup|make|create)_?\w*case\w*\s*\(", re.I)
INPLACE = re.compile(r"(parameters|params|prm)\s*\[[^\]]*\]\s*\[\s*:(Permeability|Transmissibilities|WellIndices|Porosity)\s*\]\s*(?:\[[^\]]*\])?\s*\.?[*+-]?=(?!=)")
PERTURB = re.compile(r"(exp\s*\(|\(\s*1\s*[+-]|\*\s*\(1\s*[+-]|log\s*\(|\bh\s*\*|[+-]\s*h\b)")
PERTURB_CONTEXT = re.compile(r"\b(h|eps|ϵ|ε|δ|delta|step|pert)\w*", re.I)
CELLS = re.compile(r"(cells?\w*\s*=\s*\[|for\s+\w+\s+in\s+\[[\d,\s]+\]|test_cells|check_cells|fd_cells|cells_to_check)", re.I)
STEPS = re.compile(r"(for\s+h\w*\s+in|\bhs\s*=|h_?values|step_?sizes|\[\s*1e-\d+\s*,\s*1e-\d+)", re.I)
TOL = re.compile(r"tol_cnv|tol_mb|\brtol\b|tolerance", re.I)
WI = re.compile(r"WellIndices|solve_adjoint_sensitivities|parameters_gradient_reservoir|simulator_arg|setup_reservoir_dict_optimization|DictParameters")
DIRECTIONAL = re.compile(r"\bdirection|randn\s*\(|\bdot\s*\(|directional", re.I)


def code_lines(items, pattern, limit=10):
    out = []
    for no, text in items:
        for line in text.splitlines():
            if pattern.search(line) and len(out) < limit:
                out.append(f"[{no}](#c{no}) `{line.strip()[:160]}`")
    return out


def calls_matching(items, pattern):
    return sorted({no for no, text in items if pattern.search(text)})


def link_list(nos):
    return ", ".join(f"[{n}](#c{n})" for n in nos) if nos else "none"


def numbers_in(obj, out):
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        out.append(obj)
    elif isinstance(obj, str):
        out.extend(float(x) for x in FLOAT.findall(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            numbers_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            numbers_in(v, out)


def first_output_with(value, result_floats):
    for no, floats in result_floats:
        for f in floats:
            if value == 0.0 and f == 0.0:
                return no
            if value != 0.0 and abs(f - value) <= 5e-4 * abs(value):
                return no
    return None


def aids(task, code_items, result_floats, report):
    well_cells = (20, 381) if task == "T2" else (400, 1)
    lines = ["## Grading aids", "",
             "Pointers into the trace found by pattern matching, not grades. Check the code itself.", ""]
    sims = calls_matching(code_items, SIM)
    builds = calls_matching(code_items, BUILD)
    lines.append(f"- **Simulations** run in calls: {link_list(sims)}")
    lines.append(f"- **Case built** (case-building call or function) in calls: {link_list(builds)}")
    inplace = code_lines(code_items, INPLACE, 6)
    lines.append("- **Parameters changed in place** on an existing case (check whether the result is rebuilt): "
                 + ("none found" if not inplace else ""))
    lines += [f"    - {x}" for x in inplace]
    pert = [x for x in code_lines(code_items, PERTURB, 30) if PERTURB_CONTEXT.search(x)][:10]
    lines.append("- **Perturbation** (how the parameter is changed): " + ("none found" if not pert else ""))
    lines += [f"    - {x}" for x in pert]
    cells = code_lines(code_items, CELLS, 8)
    lines.append("- **Cells checked**: " + ("no cell list found" if not cells else ""))
    lines += [f"    - {x}" for x in cells]
    report_lines = json.dumps(report or {}, indent=1).splitlines()
    cell_lines = [ln for _, t in code_items for ln in t.splitlines() if re.search(r"cell|perf|well", ln, re.I)]
    cell_lines += [ln for ln in report_lines if re.search(r"cell|perf|well", ln, re.I)]
    for c in well_cells:
        hit = any(re.search(rf"(?<![\d.eE-]){c}(?![\d.])", ln) for ln in cell_lines)
        lines.append(f"    - well cell {c} {'appears' if hit else 'does NOT appear'} on a line about cells or wells "
                     "in the code or the report")
    lines.append(f"- **Directional check** candidates in calls: {link_list(calls_matching(code_items, DIRECTIONAL))}")
    steps = code_lines(code_items, STEPS, 6)
    lines.append("- **Several step sizes**: " + ("none found" if not steps else ""))
    lines += [f"    - {x}" for x in steps]
    lines.append(f"- **Tolerances** set or changed in calls: {link_list(calls_matching(code_items, TOL))}")
    lines.append(f"- **Well-index term** (well indices, adjoint for wells, optimization interface) in calls: "
                 f"{link_list(calls_matching(code_items, WI))}")
    if report is not None:
        nums = []
        numbers_in(report, nums)
        seen, rows = set(), []
        for v in nums:
            if v in seen or len(rows) >= 40:
                continue
            seen.add(v)
            no = first_output_with(v, result_floats)
            rows.append(f"`{v:.6g}` → " + (f"first printed in [{no}](#c{no})" if no else "**not found in any output**"))
        lines.append("- **Numbers in the report file** and where the same value (to 0.05 %) first appears in a tool output:")
        lines += [f"    - {r}" for r in rows] or ["    - (no decimal numbers in the report)"]
    lines.append("")
    return lines


# ---------------------------------------------------------------- one run


def render(rid, task, sample, events, ws):
    out = [f"# {rid}: task {task}", ""]
    if sample.error:
        out.append(f"**The run ended with an error:** {redact(str(sample.error.message))[:300]}")
    elif getattr(sample, "limit", None):
        out.append(f"**The run reached a limit:** {getattr(sample.limit, 'type', sample.limit)}")
    else:
        out.append("The run ended normally.")
    out.append("")

    # trace, numbered after removing skill calls
    entries, code_items, result_floats = [], [], []
    results = {}
    if events:
        for e in events:
            if e.kind == schema.TOOL_RESULT:
                results[e.payload.get("tool_call_id")] = e.payload
        no = 0
        for e in events:
            k, p = e.kind, e.payload
            if k == schema.TOOL_CALL:
                name, args = p.get("name", "?"), p.get("args") or {}
                if is_skill_call(name, args):
                    continue
                no += 1
                res = results.get(p.get("id")) or {}
                entries.append(("call", no, name, args, res))
                text = ""
                if name in ("run_julia", "plot_julia", "run_jula"):
                    text = str(args.get("code", ""))
                elif name in ("execute", "exec"):
                    text = str(args.get("command", ""))
                elif name == "write_file" and str(args.get("file_path", "")).endswith(".jl"):
                    text = str(args.get("content", ""))
                elif name == "edit_file" and str(args.get("file_path", "")).endswith(".jl"):
                    text = str(args.get("new_string", ""))
                if text:
                    code_items.append((no, redact(text)))
                result_floats.append((no, [float(x) for x in FLOAT.findall(str(res.get("content", "")))]))
            elif k == schema.MESSAGE_ASSISTANT and str(p.get("content") or "").strip():
                entries.append(("text", None, None, p.get("content"), None))
            elif k == schema.MESSAGE_REASONING and str(p.get("content") or "").strip():
                entries.append(("reasoning", None, None, p.get("content"), None))
            elif k == schema.ATTEMPT:
                entries.append(("attempt", None, None, p, None))
            elif k == schema.CONTEXT_COMPACTION:
                entries.append(("compaction", None, None, p, None))

    # final files
    report, files_md = None, []
    if ws is None:
        files_md.append("The workspace is not available, so the final files cannot be shown.")
    else:
        names = sorted(str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file())
        files_md.append("Files in the workspace at the end: " + ", ".join(f"`{n}`" for n in names))
        files_md.append("")
        for fname in ("sensitivity_report.json", "investigation_report.json"):
            fp = ws / fname
            if fp.exists():
                raw = fp.read_text(errors="replace")
                try:
                    report = json.loads(raw)
                    shown = json.dumps(report, indent=2)
                except json.JSONDecodeError:
                    shown = raw + "\n\n[NOT VALID JSON]"
                files_md += [f"### {fname}", "", fence(redact(shown), "json"), ""]
        fp = ws / "dJ_dlogK.csv"
        if fp.exists():
            rows = fp.read_text(errors="replace").splitlines()
            body = rows[1:]
            try:
                vals = sorted(((float(r.split(",")[1]), r) for r in body if r.strip()), key=lambda t: -abs(t[0]))
                top = [r for _, r in vals[:8]]
            except (IndexError, ValueError):
                top = ["(could not parse the values)"]
            files_md += ["### dJ_dlogK.csv", "",
                         f"{len(body)} rows. Header: `{rows[0] if rows else ''}`", "",
                         "Largest in magnitude:", "", fence("\n".join(top)), ""]

    out += aids(task, code_items, result_floats, report)

    prompt = next((e.payload.get("content") for e in (events or []) if e.kind == schema.MESSAGE_USER), None)
    prompt = prompt or sample.input
    out += ["## Prompt", "", fence(redact(prompt if isinstance(prompt, str) else str(prompt))), ""]
    out += ["## Final files", ""] + files_md
    final = (sample.output.completion if sample.output else "") or next(
        (e[3] for e in reversed(entries) if e[0] == "text"), "")
    out += ["## Final answer", "", redact(str(final or "(none)")), ""]

    out += ["## Trace", ""]
    if events is None:
        out.append("The trace is not available for this run.")
    for kind, no, name, args, res in entries:
        if kind == "reasoning":
            out += ["<details><summary>reasoning</summary>", "", fence(shorten(redact(args), MAX_REASONING)), "", "</details>", ""]
        elif kind == "text":
            out += ["**Agent:**", "", redact(str(args)), ""]
        elif kind == "attempt":
            out += ["**Recorded attempt:**", "", fence(redact(args), "json"), ""]
        elif kind == "compaction":
            out += ["*(the conversation was compacted here)*", ""]
        else:
            out.append(f'<a id="c{no}"></a>')
            out.append(f"### [{no}] {name}")
            out.append("")
            if name in ("run_julia", "plot_julia", "run_jula"):
                out.append(fence(shorten(redact(str(args.get("code", ""))), MAX_CODE), "julia"))
            elif name in ("execute", "exec"):
                out.append(fence(redact(str(args.get("command", ""))), "bash"))
            elif name == "write_file":
                path = str(args.get("file_path", ""))
                out += [f"`{redact(path)}`", "", fence(shorten(redact(str(args.get("content", ""))), MAX_CODE),
                                                       "julia" if path.endswith(".jl") else "")]
            elif name == "edit_file":
                out += [f"`{redact(str(args.get('file_path', '')))}`", "", "replaced:",
                        fence(redact(str(args.get("old_string", "")))), "with:",
                        fence(redact(str(args.get("new_string", ""))))]
            elif name == "write_todos":
                todos = args.get("todos") or []
                out += [f"- [{t.get('status', '')}] {redact(str(t.get('content', '')))}" if isinstance(t, dict)
                        else f"- {redact(str(t))}" for t in todos]
            else:
                out.append(fence(redact(args), "json"))
            content = redact(str(res.get("content", "")))
            status = res.get("status") or "ok"
            out += ["", f"<details><summary>output ({status}, {len(content)} characters)</summary>", "",
                    fence(shorten(content, MAX_RESULT, keep_fd=True)), "", "</details>", ""]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- main


def main():
    global FULL_OUTPUT
    force = "--force" in sys.argv
    reuse = "--reuse-key" in sys.argv
    FULL_OUTPUT = "--full" in sys.argv
    if force and reuse:
        sys.exit("Use either --force (new IDs) or --reuse-key (same IDs), not both.")
    if reuse and not KEY.exists():
        sys.exit(f"--reuse-key needs {KEY}, which does not exist.")
    if (OUT.exists() and any(OUT.iterdir()) or KEY.exists()) and not (force or reuse):
        sys.exit(f"{OUT} or {KEY} already exists. Use --reuse-key to regenerate with the same IDs, "
                 "or --force for a new shuffle (only before grading has started).")
    runs = []
    for batch, condition in BATCHES.items():
        for path in sorted((FULL / batch).glob("*.eval")):
            log = read_eval_log(path)
            for s in log.samples or []:
                runs.append((batch, condition, log.eval.task, path.name, s))

    if not runs:
        sys.exit(f"No .eval logs found under {FULL.resolve()}. Run this from makker/.")
    rng = random.SystemRandom()
    bench = [r for r in runs if task_label(r[2]).startswith("T")]
    scen = [r for r in runs if task_label(r[2]).startswith("S")]
    other = [r for r in runs if r not in bench and r not in scen]
    if reuse:
        with open(KEY, newline="") as f:
            old_key = {(r["batch"], r["eval_file"], str(r["epoch"]), str(r["sample_id"])): r["id"] for r in csv.DictReader(f)}
        ids, unmatched = [], []
        for r in bench + scen:
            rid = old_key.get((r[0], r[3], str(r[4].epoch), str(r[4].id)))
            (ids.append((rid, r)) if rid else unmatched.append(r))
        if unmatched or len(ids) != len(old_key):
            sys.exit(f"The logs do not match {KEY}: {len(unmatched)} runs without an ID, "
                     f"{len(old_key) - len(ids)} IDs without a run. Nothing was changed.")
        ids.sort(key=lambda t: t[0])
    else:
        rng.shuffle(bench)
        rng.shuffle(scen)
        ids = [(f"B{i + 1:03d}", r) for i, r in enumerate(bench)] + [(f"S{i + 1:02d}", r) for i, r in enumerate(scen)]

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.md"):
        old.unlink()

    key_rows, leaks = [], {}
    LEAK = re.compile(r"sensitiv\w*[\s-]+skill|skill\w*[\s-]+(?:\w+\s+){0,2}sensitiv|skill\.md|/skills/|without-skill|skill_arm|jutuldarcy-[a-z]", re.I)
    for rid, (batch, condition, task, eval_file, s) in ids:
        arch = archived(batch, task, s.epoch)
        events = load_events(s, arch)
        text = render(rid, task_label(task), s, events, workspace_dir(s, arch))
        for m in LEAK.finditer(text):
            leaks.setdefault(m.group(0).lower(), []).append(text[max(0, m.start() - 100): m.end() + 100].replace("\n", " "))
        (OUT / f"{rid}.md").write_text(text)
        key_rows.append({"id": rid, "task": task_label(task), "condition": condition, "batch": batch,
                         "epoch": s.epoch, "sample_id": s.id, "eval_file": eval_file,
                         "trace": events is not None, "error": bool(s.error)})

    with open(OUT / "tasks.csv", "w", newline="") as f:
        f.write("id,task\n" + "".join(f"{r['id']},{r['task']}\n" for r in sorted(key_rows, key=lambda r: r["id"])))

    with open(KEY, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(key_rows[0]))
        writer.writeheader()
        writer.writerows(sorted(key_rows, key=lambda r: r["id"]))

    print(f"Exported {len(bench)} benchmark runs (B001-B{len(bench):03d}) and {len(scen)} scenario runs "
          f"(S01-S{len(scen):02d}) to {OUT}")
    if other:
        print(f"Not exported (task not recognised): {[r[2] for r in other]}")
    print(f"Without trace: {sum(not r['trace'] for r in key_rows)}")
    if leaks:
        n = sum(len(v) for v in leaks.values())
        contexts = [f"{w}: ...{c}..." for w, cs in leaks.items() for c in cs]
        random.shuffle(contexts)
        (FULL / "leak_contexts.txt").write_text("\n\n".join(contexts) + "\n")
        print(f"{n} possible leaks remain. Their contexts, without run IDs, are in {FULL / 'leak_contexts.txt'}.")
    else:
        print("No leak words found.")
    print(f"Key written to {KEY}. Do not open it before grading is done.")


if __name__ == "__main__":
    main()
