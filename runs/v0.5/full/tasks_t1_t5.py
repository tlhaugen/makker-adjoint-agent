"""T1-T5 of the sensitivity benchmark as separate Inspect tasks, so they can be run with 10 epochs."""
from inspect_ai import task
from makker.eval.tasks import sensitivity as _s


@task
def t1_reference():
    return _s.t1_reference()


@task
def t2_heldout():
    return _s.t2_heldout()


@task
def t3_sign_trap():
    return _s.t3_sign_trap()


@task
def t4_stale_model():
    return _s.t4_stale_model()


@task
def t5_loose_tolerance():
    return _s.t5_loose_tolerance()
