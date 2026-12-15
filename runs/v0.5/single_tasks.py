"""One Inspect task per entry, so that `makker eval <this file>` runs only what is listed."""
from inspect_ai import task

from makker.eval.tasks.sensitivity import t1_reference as _t1


@task
def t1_reference():
    return _t1()


from makker.eval.tasks.sensitivity import t3_sign_trap as _t3


@task
def t3_sign_trap():
    return _t3()
