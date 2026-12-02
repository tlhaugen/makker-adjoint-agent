# makker-adjoint-agent

This is the repository for my TMA4500 specialization project at NTNU. The project
looks at whether an AI agent can carry out adjoint-based sensitivity analysis in
the reservoir simulator JutulDarcy reliably, meaning that it computes the
gradient, checks it properly and explains what it means. To study this, I wrote
a sensitivity skill and an evaluation suite for the agent framework
[Makker](https://github.com/SINTEF-agentlab/makker), and compared the agent with
and without the skill.

## Structure

```
TMA4500_Fordypningsprosjekt/
├── Fordypningsprosjekt_latex/   the report (submodule)
├── reference/                   manual reference workflow in Julia
├── runs/                        logs and notes from the agent runs
├── makker/                      my Makker fork (separate repository)
├── makker-cond-*/               one worktree per experimental condition
└── notes/                       personal notes (not tracked)
```

The report is kept in its own repository and included as a submodule.

The agent work is in my fork of Makker,
[tlhaugen/jutul-agent](https://github.com/tlhaugen/jutul-agent), which is not
tracked here. The development branch adds the sensitivity skill and the
evaluation suite. Each experimental condition, for example the agent without
the skill or with one of the skill versions, has its own branch, and each
branch is checked out as a git worktree in its own `makker-cond-*` folder. The
conditions differ only in the skill.

The reference workflow in `reference/` is the same analysis done by hand. It
provides the values the agent's answers are scored against, and the scripts
also document the experiments behind the choices made in the evaluation. The
Julia environment is pinned to the same Jutul and JutulDarcy versions that
Makker uses.

`runs/` contains the Inspect logs from the pilot runs, together with short
summaries and the task prompts.

## Getting started

```bash
git clone --recurse-submodules https://github.com/tlhaugen/makker-adjoint-agent.git TMA4500_Fordypningsprosjekt
cd TMA4500_Fordypningsprosjekt
git clone -b makker-sensitivities https://github.com/tlhaugen/jutul-agent.git makker
git -C makker worktree add ../makker-cond-a eval/condition-a
git -C makker worktree add ../makker-cond-b-long eval/condition-b-long
git -C makker worktree add ../makker-cond-b-short eval/condition-b-short
for d in makker makker-cond-*; do (cd "${d}" && uv sync --all-extras); done
(cd makker && uv run pre-commit install)
```

To regenerate the reference and the files the evaluation scores against:

```bash
cd reference
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/04_reference_suite.jl
julia --project=. scripts/05_task_references.jl
```

The logs in `runs/` can be browsed with `inspect view`.
