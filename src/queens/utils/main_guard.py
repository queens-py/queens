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

import multiprocessing
import os
import sys
import threading
import traceback

from queens.utils.exceptions import MissingMainGuardError

# Settings of the process that tests if the main script has a main guard
TEST_PROCESS_NAME = "queens_main_guard_test"
TEST_PROCESS_TIMEOUT = 15  # in seconds
TEST_PROCESS_SHUTDOWN_TIMEOUT = 5  # in seconds
MISSING_MAIN_GUARD_EXIT_CODE = 87

MAIN_GUARD_INSTRUCTIONS = (
    "Every new process that is started by multiprocessing (e.g., a Dask worker of the Local "
    "scheduler) re-imports your main script. Without an 'if __name__ == \"__main__\":' guard, "
    "every new process therefore runs your whole QUEENS run again. Wrap your QUEENS run in a main "
    "guard such that it is only called from the main process:\n\n"
    'if __name__ == "__main__":\n'
    "    ...  # your QUEENS run, e.g., GlobalSettings, models, run_iterator(...)\n\n"
)


def exit_within_timeout() -> None:
    """Target of the test process.

    The process exits regularly to clean up, e.g., temporary directories
    of the main script. Since it also waits for threads started by the
    main script, we force the exit after a timeout.
    """
    timer = threading.Timer(TEST_PROCESS_SHUTDOWN_TIMEOUT, os._exit, args=(0,))
    timer.daemon = True  # do not wait for the timer itself
    timer.start()


def raise_if_main_guard_is_missing() -> None:
    """Raise an error in the main process if the main script is not guarded.

    Call this before starting new processes that would re-import the main script. We start a test
    process that does nothing. If the main script is not guarded, the test process runs the QUEENS
    setup again, reaches :func:`raise_if_process_is_importing_main` and stops with a dedicated exit
    code.

    Raises:
        MissingMainGuardError: If new processes would run the QUEENS setup again.
    """
    raise_if_process_is_importing_main()

    # The 'forkserver' method re-imports the main script in the same way as 'spawn'. We always use
    # 'spawn', since the fork server is shared and must not be started before Dask configures it.
    process = multiprocessing.get_context("spawn").Process(
        target=exit_within_timeout, name=TEST_PROCESS_NAME
    )
    process.start()
    process.join(TEST_PROCESS_TIMEOUT)
    if process.is_alive():
        # The main script blocks for reasons we can not determine
        process.kill()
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
    # New processes import the main script as module '__mp_main__' in their main thread, even if the
    # QUEENS setup runs in another thread. The top-level code is only active during this import, but
    # not when the process subsequently loads its target function.
    # pylint: disable-next=protected-access
    main_thread_frame = sys._current_frames().get(threading.main_thread().ident or 0)
    main_script = next(
        (
            frame.f_code.co_filename
            for frame, _ in traceback.walk_stack(main_thread_frame)
            if frame.f_code.co_name == "<module>"
            and frame.f_globals.get("__name__") == "__mp_main__"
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
