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
"""Unit tests for the detection of a missing main guard."""

import subprocess
import sys

import pytest


def run_python(arguments, cwd, stdin=None):
    """Run a new Python process.

    Args:
        arguments (list): Command line arguments for Python
        cwd (Path): Working directory of the process
        stdin (str, opt): Standard input of the process

    Returns:
        subprocess.CompletedProcess: Result of the process
    """
    return subprocess.run(
        [sys.executable, *arguments],
        input=stdin,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


SETUP_LINES = """\
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queens.utils import main_guard
def main():
    main_guard.raise_if_main_guard_is_missing()
    print("setup finished")
"""
UNGUARDED_SCRIPT = SETUP_LINES + "main()\n"


@pytest.mark.max_time_for_test(10)
@pytest.mark.parametrize(
    "arguments,main_code",
    [
        (["script.py"], "main()"),
        (["-m", "script"], "main()"),
        (["script.py"], "ThreadPoolExecutor().submit(main).result()"),
        (["script.py"], 'debug = True\nif __name__ == "__main__" or debug:\n    main()'),
    ],
)
def test_raise_if_main_guard_is_missing_in_unguarded_script(tmp_path, arguments, main_code):
    """Test that only the main process raises an error."""
    script_path = tmp_path / "script.py"
    script_path.write_text(SETUP_LINES + main_code + "\n")

    result = run_python(arguments, tmp_path)

    assert result.returncode != 0
    assert "QUEENS can not start new processes" in result.stderr
    assert str(script_path) in result.stderr
    assert "in a new process that re-imports" not in result.stderr
    assert "setup finished" not in result.stdout


@pytest.mark.max_time_for_test(10)
@pytest.mark.parametrize(
    "main_code",
    [
        'if __name__ == "__main__":\n    main()',
        'def run():\n    if __name__ != "__main__":\n        return\n    main()\nrun()',
        # A thread that never ends in the new process
        "main_guard.TEST_PROCESS_SHUTDOWN_TIMEOUT = 1\n"
        'if __name__ == "__main__":\n    main()\n'
        "else:\n    threading.Thread(target=threading.Event().wait).start()",
        # A new process that never finishes the import
        'main_guard.TEST_PROCESS_TIMEOUT = 2\nif __name__ == "__main__":\n    main()\n'
        "else:\n    time.sleep(1000)",
    ],
)
def test_raise_if_main_guard_is_missing_in_safe_script(tmp_path, main_code):
    """Test that scripts run if new processes do not repeat the setup."""
    (tmp_path / "script.py").write_text(SETUP_LINES + main_code + "\n")

    result = run_python(["script.py"], tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("setup finished") == 1


@pytest.mark.max_time_for_test(10)
def test_raise_if_main_guard_is_missing_cleans_up(tmp_path):
    """Test that the test process cleans up what the main script creates."""
    temporary_directory = tmp_path / "temporary"
    temporary_directory.mkdir()
    main_code = f"""\
import tempfile
directory = tempfile.TemporaryDirectory(dir={str(temporary_directory)!r})
print("directory created", flush=True)
if __name__ == "__main__":
    main()
"""
    (tmp_path / "script.py").write_text(SETUP_LINES + main_code)

    result = run_python(["script.py"], tmp_path)

    assert result.returncode == 0, result.stderr
    # Once in the main process and once in the test process
    assert result.stdout.count("directory created") == 2
    assert not list(temporary_directory.iterdir())


@pytest.mark.max_time_for_test(10)
def test_raise_if_main_guard_is_missing_in_package_entry_point(tmp_path):
    """Test that the entry point of a package needs no main guard."""
    package_path = tmp_path / "package"
    package_path.mkdir()
    (package_path / "__init__.py").touch()
    (package_path / "__main__.py").write_text(UNGUARDED_SCRIPT)

    result = run_python(["-m", "package"], tmp_path)

    assert result.returncode == 0, result.stderr
    assert "setup finished" in result.stdout


@pytest.mark.max_time_for_test(10)
def test_raise_if_main_guard_is_missing_without_main_file(tmp_path):
    """Test that code that does not belong to a file needs no main guard."""
    result = run_python(["-"], tmp_path, stdin=UNGUARDED_SCRIPT)

    assert result.returncode == 0, result.stderr
    assert "setup finished" in result.stdout


@pytest.mark.max_time_for_test(10)
@pytest.mark.parametrize("start_method", ["spawn", "forkserver"])
def test_raise_if_process_is_importing_main_in_unguarded_script(tmp_path, start_method):
    """Test the error in a new process for a script without main guard."""
    script_path = tmp_path / "script.py"
    script_path.write_text(f"""\
import multiprocessing
from queens.utils.main_guard import raise_if_process_is_importing_main
raise_if_process_is_importing_main()
process = multiprocessing.get_context("{start_method}").Process(target=print)
process.start()
process.join()
print(f"exitcode: {{process.exitcode}}")
""")

    result = run_python([str(script_path)], tmp_path)

    assert "MissingMainGuardError" in result.stderr
    assert str(script_path) in result.stderr
    assert "exitcode: 1" in result.stdout


@pytest.mark.max_time_for_test(10)
def test_raise_if_process_is_importing_main_in_module_of_target(tmp_path):
    """Test that a target module may contain a QUEENS setup."""
    target_module = """\
from queens.utils.main_guard import raise_if_process_is_importing_main
raise_if_process_is_importing_main()
def target():
    print("target finished")
"""
    script = """\
import multiprocessing
if __name__ == "__main__":
    from target_module import target
    process = multiprocessing.get_context("spawn").Process(target=target)
    process.start()
    process.join()
"""
    (tmp_path / "target_module.py").write_text(target_module)
    (tmp_path / "script.py").write_text(script)

    result = run_python(["script.py"], tmp_path)

    assert "MissingMainGuardError" not in result.stderr
    assert "target finished" in result.stdout
