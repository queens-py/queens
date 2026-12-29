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
"""Integration tests for the main guard check of the local scheduler."""

import os
import subprocess
import sys

import nbformat
import numpy as np
import pytest
from nbclient import NotebookClient

from example_simulator_functions.ishigami90 import ishigami90
from queens.utils.io import load_result

EXPERIMENT_NAME = "main_guard"
NUM_SAMPLES = 4


@pytest.fixture(name="queens_run_script")
def fixture_queens_run_script(tmp_path):
    """Code that defines a function with a complete QUEENS run."""
    return f"""\
from queens.distributions import Uniform
from queens.drivers import Function
from queens.global_settings import GlobalSettings
from queens.iterators import MonteCarlo
from queens.main import run_iterator
from queens.models import Simulation
from queens.parameters import Parameters
from queens.schedulers import Local

def main():
    global_settings = GlobalSettings("{EXPERIMENT_NAME}", output_dir={str(tmp_path)!r})
    with global_settings:
        x = Uniform(lower_bound=-3.14, upper_bound=3.14)
        parameters = Parameters(x1=x, x2=x, x3=x)
        driver = Function(parameters=parameters, function="ishigami90")
        scheduler = Local(
            global_settings.experiment_name, num_jobs=2, experiment_base_dir={str(tmp_path)!r}
        )
        iterator = MonteCarlo(
            model=Simulation(scheduler=scheduler, driver=driver),
            parameters=parameters,
            global_settings=global_settings,
            seed=42,
            num_samples={NUM_SAMPLES},
            result_description={{"write_results": True, "plot_results": False}},
        )
        run_iterator(iterator, global_settings=global_settings)

"""


@pytest.fixture(name="result_file")
def fixture_result_file(tmp_path):
    """Path to the result file of the QUEENS run."""
    return tmp_path / f"{EXPERIMENT_NAME}.pickle"


def assert_results_are_correct(result_file):
    """Compare the results of the QUEENS run to a direct function evaluation.

    Args:
        result_file (Path): Path to the result file of the QUEENS run
    """
    results = load_result(result_file)
    samples = results["input_data"]
    assert samples.shape == (NUM_SAMPLES, 3)
    np.testing.assert_allclose(
        results["raw_output_data"]["result"].flatten(), ishigami90(*samples.T).flatten()
    )


def run_script(script_path, code, **environment):
    """Write code to a script and run it in a new Python process.

    Args:
        script_path (Path): Path to the script
        code (str): Code of the script
        environment (dict): Additional environment variables

    Returns:
        subprocess.CompletedProcess: Result of the script run
    """
    script_path.write_text(code)
    return subprocess.run(
        [sys.executable, str(script_path)],
        env=os.environ | environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


@pytest.mark.max_time_for_test(30)
def test_local_in_script_without_main_guard(tmp_path, queens_run_script, result_file):
    """Test that the main process fails before starting any workers."""
    script_path = tmp_path / "script.py"

    result = run_script(
        script_path,
        queens_run_script + "main()\n",
        DASK_DISTRIBUTED__WORKER__MULTIPROCESSING_METHOD="spawn",
    )

    assert result.returncode != 0
    assert "MissingMainGuardError" in result.stderr
    # Only the main process raises the error with this message
    assert f"because your main script '{script_path}' is not protected" in result.stderr
    assert not result_file.exists()


@pytest.mark.max_time_for_test(30)
@pytest.mark.parametrize("start_method", ["spawn", "forkserver"])
def test_local_in_script_with_main_guard(tmp_path, queens_run_script, result_file, start_method):
    """Test that a complete QUEENS run in a script with main guard succeeds."""
    script_path = tmp_path / "script.py"
    result = run_script(
        script_path,
        queens_run_script + 'if __name__ == "__main__":\n    main()\n',
        DASK_DISTRIBUTED__WORKER__MULTIPROCESSING_METHOD=start_method,
    )

    assert result.returncode == 0, result.stderr
    assert_results_are_correct(result_file)


@pytest.mark.max_time_for_test(30)
def test_local_with_forked_workers_without_main_guard(tmp_path, queens_run_script, result_file):
    """Test that forked Dask workers need no main guard."""
    result = run_script(
        tmp_path / "script.py",
        queens_run_script + "main()\n",
        DASK_DISTRIBUTED__WORKER__MULTIPROCESSING_METHOD="fork",
    )

    assert result.returncode == 0, result.stderr
    assert_results_are_correct(result_file)


@pytest.mark.max_time_for_test(30)
def test_local_in_notebook_without_main_guard(queens_run_script, result_file):
    """Test that a QUEENS run in a notebook succeeds without a main guard."""
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(queens_run_script + "main()\n")]
    )

    NotebookClient(notebook, timeout=60, kernel_name="python3").execute()

    assert_results_are_correct(result_file)
