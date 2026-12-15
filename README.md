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
├── runs/                        logs, task selection and tools for the agent runs
├── makker/                      my Makker fork (separate repository)
└── notes/                       personal notes (not tracked)
```

The report is kept in its own repository and included as a submodule.

The agent work is in my fork of Makker,
[tlhaugen/jutul-agent](https://github.com/tlhaugen/jutul-agent), which is not
tracked here. The development branch, `sensitivities-v0.5`, is based on Makker
0.5.0 and adds the sensitivity skill and the evaluation suite. All experimental
conditions run from this one checkout, so that they share the same code and
differ only in the skill. The condition with the skill uses the checkout as it
is, the condition without it turns the skill off with `--without-skill`, and in
the skill comparison the long version replaces it with `--skill`.

The reference workflow in `reference/` is the same analysis done by hand. It
provides the values the agent's answers are scored against, and the scripts
also document the experiments behind the choices made in the evaluation. The
Julia environment is pinned to the same Jutul and JutulDarcy versions that
Makker uses.

`runs/` contains the Inspect logs from the agent runs, the frozen skill
versions, the wrappers that select single tasks, and the scripts used to
summarise the logs. `runs/README.md` describes the layout.

## Getting started

```bash
git clone --recurse-submodules https://github.com/tlhaugen/makker-adjoint-agent.git TMA4500_Fordypningsprosjekt
cd TMA4500_Fordypningsprosjekt
git clone -b sensitivities-v0.5 https://github.com/tlhaugen/jutul-agent.git makker
(cd makker && uv sync --all-extras && uv run pre-commit install)
```

The runs use the language models served on NTNU's IDUN cluster. This needs an
IDUN API key, Makker's `providers.toml` for IDUN, and NTNU's network or VPN:

```bash
cd makker
uv run makker key idun
uv run makker doctor --model idun:moonshotai/Kimi-K2.6
```

## Running the evaluation

From `makker/`, with the skill, without it, and with the long version:

```bash
uv run makker eval ../runs/v0.5/single_tasks.py --model idun:moonshotai/Kimi-K2.6 --epochs 3 --log-dir ../runs/v0.5/<name>/B
uv run makker eval ../runs/v0.5/single_tasks.py --model idun:moonshotai/Kimi-K2.6 --epochs 3 --without-skill jutuldarcy-sensitivities --log-dir ../runs/v0.5/<name>/A
uv run makker eval ../runs/v0.5/single_tasks.py --model idun:moonshotai/Kimi-K2.6 --epochs 3 --skill ../runs/v0.5/skills/long/jutuldarcy-sensitivities --log-dir ../runs/v0.5/<name>/long
```

The whole benchmark and the investigation scenarios are the suites
`sensitivity` and `sensitivity_scenarios`, for example
`uv run makker eval sensitivity --epochs 10`.

The experiment in the report was run with the wrappers in `runs/v0.5/full/`
(condition A adds `--without-skill jutuldarcy-sensitivities` and logs to `A/`
and `A2/`):

```bash
uv run makker eval ../runs/v0.5/full/tasks_t1_t5.py --model idun:moonshotai/Kimi-K2.6 --epochs 10 --log-dir ../runs/v0.5/full/B
uv run makker eval ../runs/v0.5/full/tasks_t6.py --model idun:moonshotai/Kimi-K2.6 --epochs 5 --log-dir ../runs/v0.5/full/B2
uv run makker eval sensitivity_scenarios --model idun:moonshotai/Kimi-K2.6 --epochs 3 --log-dir ../runs/v0.5/full/B2
```

To summarise the runs:

```bash
uv run python ../runs/tools/inspect_runs.py "../runs/v0.5/<name>/*/*.eval" 3
```

## Reference

To regenerate the reference and the files the evaluation scores against:

```bash
cd reference
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/04_reference_suite.jl
julia --project=. scripts/05_task_references.jl
```

The logs in `runs/` can be browsed with `inspect view`.