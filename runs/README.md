# runs

Inspect logs (.eval), grading, results and notes from the agent runs for the TMA4500 project
"Reliable Agent-Based Adjoint Sensitivity Analysis in JutulDarcy".
Condition A: `--without-skill jutuldarcy-sensitivities`. Condition B: the skill on the branch.

## tools/
Run from makker/ with `uv run python ../runs/tools/<script>`. The scripts assume the folder layout
below, so update them if anything is moved. Scripts marked (+) need extra packages; the full command
is at the top of the script.

Inspecting logs:
- inspect_runs.py       per-run summary: scores, tool calls, files written, last tool calls (produced summary.txt)
- print_scores.py       all scores with explanations (produced v0.5/full/scores_2.txt)
- check_wi_attempts.py  each run's attempts to compute the well-index term, with ok/ERROR
- check_skill_read.py   which skill version's text appears in each trace (used for the skill comparison)
- pilot_costs.py        cost of the pilot and skill comparison runs
- archive_runs.py       copies the Makker trace and workspace of every full run to v0.5/full/archive/

Grading and results, in the order they are used:
1. export_blind.py      writes one blinded Markdown file per run to v0.5/full/blind/, and v0.5/full/key.csv
2. join_unblind.py (+)  joins the graded sheet, key.csv and the logs (produced the unblinded sheet and unblinded_join.csv)
3. results_stats.py (+)    the statistics (produced v0.5/full/results_stats.txt)
4. results_figures.py (+)  the result figures gradient_error.pdf and reliability.pdf, written to the report's figs/

Do not run export_blind.py with `--force`: it makes a new shuffle, and the grades would no longer
match key.csv.

## v0.5/  (results used in the report)
Makker 0.5.0, fork branch sensitivities-v0.5, commit in freeze/makker_commit.txt.
- full/        the experiment
  - A/, B/     T1-T5, 10 runs per task and condition (summary.txt, run.out)
  - A2/, B2/   T6 (5 runs) and S1-S3 (3 runs each); A2 T6: run 4 ended in a connection error, run 5 was cancelled
  - tasks_t1_t5.py, tasks_t6.py   wrappers selecting single tasks
  - scores_2.txt                  scores for A2/B2
  - blind/                        the blinded runs (B001-B110 benchmark, S01-S18 scenarios), tasks.csv,
                                  the empty and the graded scoring sheet, and the report from the agent grading
  - key.csv                       links each blinded id to task, condition and log
  - sensitivity_scoring_sheet_unblinded.xlsx   the final grades with condition and automatic outcome
  - unblinded_join.csv            every score and explanation per run
  - results_stats.txt             the statistics used in the report
  - archive/                      raw traces and workspaces (about 660 MB); kept locally, not in git
- freeze/      commit hash, package versions, and Manifest.toml before, between and after the runs (identical)
- skills/      frozen skill versions: long/ and short_v2/ (the revised short skill used in condition B)
- skillsel/    skill comparison, round 1 (original short vs long)
- skillsel2/   skill comparison, round 2 (revised short vs long)
- pilot/, smoke/   pilot and smoke runs on 0.5.0; excluded/ holds logs left out of the summaries
- single_tasks.py  wrapper used for single-task runs

## v0.4/  (development history, not used in the report results)
Earlier versions of the agent, tasks and prompts.
- smoke/, pilot/, pilot2/, pilot3/, skillsel/ with their notes; excluded/ holds logs left out of the summaries
- pilot/canary/, pilot/old/      runs of the canary task, and the first T1 runs (18 November)
- pilot/prompts_superseded.txt   an earlier version of the task prompts
- pilot/B/t1_run*_workspace/     files written by the agent in two early runs
