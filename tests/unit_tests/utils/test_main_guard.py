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

import multiprocessing
import subprocess
import sys

import pytest

from queens.utils.exceptions import MissingMainGuardError
from queens.utils.main_guard import (
    is_process_importing_main,
    raise_if_main_guard_is_missing,
    raise_if_process_is_importing_main,
)


@pytest.fixture(name="process_importing_main")
def fixture_process_importing_main(monkeypatch):
    """Mimic a new process that is (re-)importing the main script."""
    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)


def test_is_process_importing_main_false_in_main_process():
    """Test that the main process is not detected."""
    assert not is_process_importing_main()


@pytest.mark.usefixtures("process_importing_main")
def test_is_process_importing_main_true_while_inheriting():
    """Test that a bootstrapping process is detected."""
    assert is_process_importing_main()


def test_raise_if_process_is_importing_main_passes_in_main_process():
    """Test that no error is raised in the main process."""
    raise_if_process_is_importing_main()


@pytest.mark.usefixtures("process_importing_main")
def test_raise_if_process_is_importing_main_raises_while_inheriting():
    """Test that an informative error is raised while inheriting."""
    with pytest.raises(MissingMainGuardError, match='if __name__ == "__main__":'):
        raise_if_process_is_importing_main()


def test_raise_if_main_guard_is_missing_passes_in_pytest():
    """Test that no error is raised if pytest is the main script."""
    raise_if_main_guard_is_missing()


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
from queens.utils.main_guard import raise_if_main_guard_is_missing
def main():
    raise_if_main_guard_is_missing()
    print("setup finished")
"""
UNGUARDED_SCRIPT = SETUP_LINES + "main()\n"


@pytest.mark.max_time_for_test(10)
@pytest.mark.parametrize("arguments", [["script.py"], ["-m", "script"]])
def test_raise_if_main_guard_is_missing_in_unguarded_script(tmp_path, arguments):
    """Test that the error points to the unguarded line of the script."""
    script_path = tmp_path / "script.py"
    script_path.write_text(UNGUARDED_SCRIPT)

    result = run_python(arguments, tmp_path)

    assert result.returncode != 0
    assert "MissingMainGuardError" in result.stderr
    assert "The code in line 5 of your main script" in result.stderr
    assert "script.py" in result.stderr
    assert "setup finished" not in result.stdout


@pytest.mark.max_time_for_test(10)
@pytest.mark.parametrize("condition", ['__name__ == "__main__"', '"__main__" == __name__'])
def test_raise_if_main_guard_is_missing_in_guarded_script(tmp_path, condition):
    """Test that a script with main guard runs without error."""
    (tmp_path / "script.py").write_text(SETUP_LINES + f"if {condition}:\n    main()\n")

    result = run_python(["script.py"], tmp_path)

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
