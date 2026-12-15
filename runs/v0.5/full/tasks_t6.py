"""T6 of the sensitivity benchmark as a separate Inspect task, run with 5 epochs."""
from inspect_ai import task
from makker.eval.tasks import sensitivity as _s


@task
def t6_interpretation():
    return _s.t6_interpretation()
