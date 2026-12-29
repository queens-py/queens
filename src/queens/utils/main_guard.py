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

import inspect
import multiprocessing
import os
import sys
from multiprocessing.context import BaseContext

from queens.utils.exceptions import MissingMainGuardError

# Name and exit code of the process that tests if the main script has a main guard
TEST_PROCESS_NAME = "queens_main_guard_test"
MISSING_MAIN_GUARD_EXIT_CODE = 87

MAIN_GUARD_INSTRUCTIONS = (
    "Every new process that is started by multiprocessing (e.g., a Dask worker of the Local "
    "scheduler) re-imports your main script. Without an 'if __name__ == \"__main__\":' guard, "
    "every new process therefore runs your whole QUEENS run again. Wrap your QUEENS run in a main "
    "guard such that it is only called from the main process:\n\n"
    'if __name__ == "__main__":\n'
    "    ...  # your QUEENS run, e.g., GlobalSettings, models, run_iterator(...)\n\n"
)


def do_nothing() -> None:
    """Target of the test process."""


def raise_if_main_guard_is_missing(context: BaseContext) -> None:
    """Raise an error in the main process if the main script is not guarded.

    Call this before starting new processes that would re-import the main script. We start a test
    process that does nothing. If the main script is not guarded, the test process runs the QUEENS
    setup again, reaches :func:`raise_if_process_is_importing_main` and stops with a dedicated exit
    code.

    Args:
        context: Multiprocessing context that is used to start the new processes

    Raises:
        MissingMainGuardError: If new processes would run the QUEENS setup again.
    """
    raise_if_process_is_importing_main()

    # The base class of the contexts does not define the process class
    process = context.Process(  # type: ignore[attr-defined]
        target=do_nothing, name=TEST_PROCESS_NAME
    )
    process.start()
    process.join()

    # Other errors are not related to the main guard and are reported by the actual processes
    if process.exitcode == MISSING_MAIN_GUARD_EXIT_CODE:
        main_script = getattr(sys.modules["__main__"], "__file__", None)
        raise MissingMainGuardError(
            f"\n\nQUEENS can not start new processes, because your main script '{main_script}' "
            "is not protected by a main guard.\n" + MAIN_GUARD_INSTRUCTIONS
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
    # New processes import the main script as module '__mp_main__'. Its top-level code is only
    # active during this import, but not when the process subsequently loads its target function.
    main_script = next(
        (
            frame_info.filename
            for frame_info in inspect.stack(context=0)
            if frame_info.function == "<module>"
            and frame_info.frame.f_globals.get("__name__") == "__mp_main__"
        ),
        None,
    )
    if main_script is None:
        return

    if multiprocessing.current_process().name == TEST_PROCESS_NAME:
        # Stop immediately and without output, the main process raises the error
        os._exit(MISSING_MAIN_GUARD_EXIT_CODE)  # pylint: disable=protected-access

    raise MissingMainGuardError(
        "\n\nQUEENS is being set up in a new process that re-imports your main script "
        f"'{main_script}'.\n" + MAIN_GUARD_INSTRUCTIONS
    )
