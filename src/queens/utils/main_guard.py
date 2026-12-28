#
# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2024-2025, QUEENS contributors.
#
# This file is part of QUEENS.
#
# QUEENS is free software: you can redistribute it and/or modify it under the terms of the GNU
# Lesser General Public License as published by the Free Software Foundation, either version 3 of
# the License, or (at your option) any later version. QUEENS is distributed in the hope that it will
# be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more details. You
# should have received a copy of the GNU Lesser General Public License along with QUEENS. If not,
# see <https://www.gnu.org/licenses/>.
#
"""Utils to detect a main script without ``if __name__ == "__main__":`` guard.

With the ``spawn`` and ``forkserver`` start methods of
``multiprocessing``, which are used, e.g., by the Dask workers of the
``Local`` scheduler, every new process re-imports the main script. If
the QUEENS setup of the script is not protected by an ``if __name__ ==
"__main__":`` guard, each new process runs the whole QUEENS setup again.
The underlying errors, e.g., "Nanny failed to start" for Dask, do not
point to this cause, so we detect it ourselves and raise an informative
error instead.
"""

import ast
import inspect
import multiprocessing
import sys
import tokenize
from multiprocessing import spawn

from queens.utils.exceptions import MissingMainGuardError

MAIN_GUARD_INSTRUCTIONS = (
    "Every new process that is started by multiprocessing (e.g., a Dask worker of the Local "
    "scheduler) re-imports your main script. Without an 'if __name__ == \"__main__\":' guard, "
    "every new process therefore runs your whole QUEENS run again. Wrap your QUEENS run in a main "
    "guard such that it is only called from the main process:\n\n"
    'if __name__ == "__main__":\n'
    "    ...  # your QUEENS run, e.g., GlobalSettings, models, run_iterator(...)\n\n"
)


def is_process_importing_main() -> bool:
    """Check if this is a new process importing the main script.

    This mirrors the check of the Python standard library in
    ``multiprocessing.spawn._check_not_importing_main``: while a process started via ``spawn`` or
    ``forkserver`` is bootstrapping, i.e., while it imports the main script, the attribute
    ``_inheriting`` of the current process is set to True. It is not set for processes started
    via ``fork``, since they do not re-import the main script.

    Returns:
        True if the main script is being (re-)imported by a new process.
    """
    return getattr(multiprocessing.current_process(), "_inheriting", False)


def do_new_processes_import_main() -> bool:
    """Check if new processes would (re-)import the main script.

    This is the case for Python scripts, but not for, e.g., Jupyter notebooks, since their main
    module does not belong to a file. Instead of detecting notebooks, we use the instructions that
    ``multiprocessing`` itself passes to new processes.

    Returns:
        True if processes started via ``spawn`` or ``forkserver`` import the main script.
    """
    preparation_data = spawn.get_preparation_data("main_guard_check")
    return "init_main_from_path" in preparation_data or "init_main_from_name" in preparation_data


def find_unguarded_main_statement() -> tuple[str, int] | None:
    """Find the currently executed main script statement if it is not guarded.

    The call stack is searched for the top-level statement of the main script that led to the call
    of this function. The statement counts as guarded if it is part of an ``if`` statement whose
    condition uses ``__name__``.

    Returns:
        Path of the main script and line number of the unguarded statement. None if the statement is
            guarded or can not be determined, e.g., because the source code is not available.
    """
    main_namespace = vars(sys.modules["__main__"])
    frame = inspect.currentframe()
    while frame is not None and not (
        frame.f_code.co_name == "<module>" and frame.f_globals is main_namespace
    ):
        frame = frame.f_back
    if frame is None:
        return None

    script_path, line_number = frame.f_code.co_filename, frame.f_lineno
    try:
        with tokenize.open(script_path) as script:
            syntax_tree = ast.parse(script.read())
    except (OSError, SyntaxError, ValueError):
        return None

    for node in ast.walk(syntax_tree):
        if (
            isinstance(node, ast.If)
            and node.lineno <= line_number <= (node.end_lineno or node.lineno)
            and any(
                isinstance(child, ast.Name) and child.id == "__name__"
                for child in ast.walk(node.test)
            )
        ):
            return None

    return script_path, line_number


def raise_if_main_guard_is_missing() -> None:
    """Raise an error in the main process if the main script is not guarded.

    Call this before starting new processes that would re-import the main script.

    Raises:
        MissingMainGuardError: If new processes would run the current statement of the main script
            again.
    """
    if not do_new_processes_import_main():
        return

    unguarded_statement = find_unguarded_main_statement()
    if unguarded_statement is None:
        return

    script_path, line_number = unguarded_statement
    raise MissingMainGuardError(
        f"\n\nThe code in line {line_number} of your main script '{script_path}' starts new "
        "processes, but is not protected by a main guard.\n" + MAIN_GUARD_INSTRUCTIONS
    )


def raise_if_process_is_importing_main() -> None:
    """Raise an error if a new process imports the main script.

    Call this at the start of the QUEENS setup. In contrast to
    :func:`raise_if_main_guard_is_missing`, the error is raised in the new process. This covers new
    processes that are started without a prior check in the main process, e.g., by
    ``multiprocessing`` pools.

    Raises:
        MissingMainGuardError: If called while a new process (re-)imports the main script.
    """
    if not is_process_importing_main():
        return

    # While the main script is re-imported, it is executed as module '__mp_main__'
    main_script = getattr(sys.modules.get("__mp_main__"), "__file__", None)
    script_description = f"your main script '{main_script}'" if main_script else "your main script"

    raise MissingMainGuardError(
        f"\n\nQUEENS is being set up in a new process that re-imports {script_description}.\n"
        + MAIN_GUARD_INSTRUCTIONS
    )
