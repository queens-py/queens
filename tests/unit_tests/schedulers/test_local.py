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
"""Unit tests for the local scheduler."""

import dask
import pytest

from queens.schedulers import Local
from queens.schedulers._dask import Dask


@pytest.mark.parametrize(
    "start_method,is_checked", [("spawn", True), ("forkserver", True), ("fork", False)]
)
def test_init_checks_main_guard(mocker, tmp_path, start_method, is_checked):
    """Test that the main guard check is skipped for forked workers."""
    mocker.patch.object(Dask, "__init__", return_value=None)  # do not start any workers
    check = mocker.patch("queens.schedulers.local.raise_if_main_guard_is_missing")

    with dask.config.set({"distributed.worker.multiprocessing-method": start_method}):
        Local("experiment", experiment_base_dir=tmp_path)

    assert check.called == is_checked
