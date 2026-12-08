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
"""Unit tests for the AdaptiveSampling iterator."""

from unittest.mock import Mock

import numpy as np
import pytest

from queens.distributions.normal import Normal
from queens.iterators.adaptive_sampling import AdaptiveSampling
from queens.iterators.sequential_monte_carlo_chopin import SequentialMonteCarloChopin
from queens.models.likelihoods.gaussian import Gaussian
from queens.parameters.parameters import Parameters
from queens.utils.io import load_result


def create_adaptive_sampling_iterator(global_settings, parameters, initial_train_samples):
    """Create an AdaptiveSampling iterator with mocked models.

    The forward model output is the sample plus the sum of its entries.
    With zero observations, the training sample closest to the origin
    has the highest log likelihood.
    """
    num_parameters = parameters.num_parameters

    def evaluate_surrogate(samples):
        surrogate.num_evaluations += len(samples)
        log_likelihood = -5.0 * np.sum((samples - 0.5) ** 2, axis=1)
        return {"result": log_likelihood.reshape(-1, 1)}

    # Mock the evaluate function of the surrogate
    surrogate = Mock(num_evaluations=0)
    surrogate.evaluate.side_effect = evaluate_surrogate

    # Mock the evaluate function of the forward model, output is (num_parameters + 1)-dimensional
    forward_model = Mock()
    forward_model.evaluate.side_effect = lambda samples: {
        "result": np.column_stack((samples, samples.sum(axis=1)))
    }

    likelihood_model = Gaussian(
        forward_model=forward_model,
        observations=np.zeros(num_parameters + 1),
        noise_type="fixed_variance",
        noise_value=1.0,
    )

    solving_iterator = SequentialMonteCarloChopin(
        model=surrogate,
        parameters=parameters,
        global_settings=global_settings,
        seed=42,
        num_particles=30,
        resampling_threshold=0.8,
        resampling_method="residual",
        feynman_kac_model="adaptive_tempering",
        waste_free=True,
        num_rejuvenation_steps=3,
        max_feval=100_000,
        result_description={},
    )

    iterator = AdaptiveSampling(
        model=surrogate,
        parameters=parameters,
        global_settings=global_settings,
        likelihood_model=likelihood_model,
        initial_train_samples=initial_train_samples,
        solving_iterator=solving_iterator,
        num_new_samples=2,
        num_steps=1,
    )

    return iterator


@pytest.fixture(name="adaptive_sampling_iterator")
def fixture_adaptive_sampling_iterator(global_settings):
    """Fixture for AdaptiveSampling iterator with a single vector parameter."""
    parameters = Parameters(x=Normal(mean=[0.0, 0.0], covariance=np.eye(2)))
    initial_train_samples = np.array([[0.1, 0.2], [0.3, 0.4]])
    return create_adaptive_sampling_iterator(global_settings, parameters, initial_train_samples)


@pytest.mark.parametrize(
    "parameters",
    [
        pytest.param(
            Parameters(x=Normal(mean=[0.0, 0.0], covariance=np.eye(2))),
            id="vector",
        ),
        pytest.param(
            Parameters(
                x=Normal(mean=[0.0, 0.0], covariance=np.eye(2)),
                y=Normal(mean=0.0, covariance=1.0),
            ),
            id="vector_and_scalar",
        ),
    ],
)
def test_adaptive_sampling_inserts_max_likelihood_sample(global_settings, parameters):
    """Insert the max-likelihood training sample for multi-dim layouts."""
    num_parameters = parameters.num_parameters
    # The first training sample is closest to the origin and has the highest log likelihood.
    initial_train_samples = np.array(
        [0.1 * np.arange(1, num_parameters + 1), 0.1 * np.arange(1, num_parameters + 1) + 0.2]
    )
    max_likelihood_sample = initial_train_samples[0]

    iterator = create_adaptive_sampling_iterator(global_settings, parameters, initial_train_samples)
    iterator.run()

    results = load_result(global_settings.result_file(".pickle"))
    final_particles = results["particles"][-1]
    final_weights = results["weights"][-1]
    assert final_particles.shape[1] == num_parameters
    assert results["x_train_new"][-1].shape == (2, num_parameters)
    assert np.isfinite(final_particles).all()
    np.testing.assert_allclose(final_weights.sum(), 1.0)

    # The max-likelihood sample must be inserted into the particle set with all entries in the
    # right fields. Waste-free SMC keeps the chain starting points, so the inserted sample
    # remains in the final particles.
    assert (final_particles == max_likelihood_sample).all(axis=1).any()


def test_filter_failed_evaluations_some_failures(adaptive_sampling_iterator):
    """Test _filter_failed_evaluations when some evaluations fail."""
    # Set up test data with some NaN values (row 1 has NaN)
    adaptive_sampling_iterator.x_train = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    adaptive_sampling_iterator.model_outputs = np.array(
        [[1.0, 2.0, 3.0], [np.nan, 5.0, 6.0], [7.0, 8.0, 9.0]]
    )
    adaptive_sampling_iterator.x_train_new = np.array([[0.3, 0.4], [0.5, 0.6]])

    # Run the method
    adaptive_sampling_iterator._filter_failed_evaluations()  # pylint: disable=protected-access

    # Verify successful evaluations remain (rows 0 and 2)
    expected_x_train = np.array([[0.1, 0.2], [0.5, 0.6]])
    expected_model_outputs = np.array([[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]])

    np.testing.assert_array_equal(adaptive_sampling_iterator.x_train, expected_x_train)
    np.testing.assert_array_equal(adaptive_sampling_iterator.model_outputs, expected_model_outputs)

    # Verify failed evaluations were stored (row 1)
    expected_x_train_failed = np.array([[0.3, 0.4]])
    expected_model_outputs_failed = np.array([[np.nan, 5.0, 6.0]])

    np.testing.assert_array_equal(
        adaptive_sampling_iterator.x_train_failed, expected_x_train_failed
    )
    np.testing.assert_array_equal(
        adaptive_sampling_iterator.model_outputs_failed, expected_model_outputs_failed
    )


def test_filter_failed_evaluations_all_failures(adaptive_sampling_iterator):
    """Test _filter_failed_evaluations when all evaluations fail."""
    # Set up test data with all NaN values
    adaptive_sampling_iterator.x_train = np.array([[0.1, 0.2], [0.3, 0.4]])
    adaptive_sampling_iterator.model_outputs = np.array([[np.nan, 2.0, 3.0], [4.0, np.nan, 6.0]])
    adaptive_sampling_iterator.x_train_new = np.array([[0.1, 0.2], [0.3, 0.4]])

    # Run the method
    adaptive_sampling_iterator._filter_failed_evaluations()  # pylint: disable=protected-access

    # Verify all evaluations were filtered out
    assert adaptive_sampling_iterator.x_train.shape[0] == 0
    assert adaptive_sampling_iterator.model_outputs.shape[0] == 0

    # Verify all failed evaluations were stored
    expected_x_train_failed = np.array([[0.1, 0.2], [0.3, 0.4]])
    np.testing.assert_array_equal(
        adaptive_sampling_iterator.x_train_failed, expected_x_train_failed
    )
    assert adaptive_sampling_iterator.model_outputs_failed.shape[0] == 2


def test_filter_failed_evaluations_multiple_calls(adaptive_sampling_iterator):
    """Test _filter_failed_evaluations across multiple calls."""
    # First call with one failure
    adaptive_sampling_iterator.x_train = np.array([[0.1, 0.2], [0.3, 0.4]])
    adaptive_sampling_iterator.model_outputs = np.array([[np.nan, 2.0, 3.0], [4.0, 5.0, 6.0]])
    adaptive_sampling_iterator.x_train_new = np.array([[0.1, 0.2], [0.3, 0.4]])

    adaptive_sampling_iterator._filter_failed_evaluations()  # pylint: disable=protected-access

    # Verify first filtering
    assert adaptive_sampling_iterator.x_train_failed.shape[0] == 1
    np.testing.assert_array_equal(adaptive_sampling_iterator.x_train_failed, [[0.1, 0.2]])

    # Second call with another failure
    adaptive_sampling_iterator.x_train = np.array([[0.3, 0.4], [0.5, 0.6]])
    adaptive_sampling_iterator.model_outputs = np.array([[4.0, 5.0, 6.0], [7.0, np.nan, 9.0]])
    adaptive_sampling_iterator.x_train_new = np.array([[0.5, 0.6]])

    adaptive_sampling_iterator._filter_failed_evaluations()  # pylint: disable=protected-access

    # Verify failed evaluations were accumulated
    assert adaptive_sampling_iterator.x_train_failed.shape[0] == 2
    expected_x_train_failed = np.array([[0.1, 0.2], [0.5, 0.6]])
    np.testing.assert_array_equal(
        adaptive_sampling_iterator.x_train_failed, expected_x_train_failed
    )


def test_core_run_plots_latest_iteration_after_restart(adaptive_sampling_iterator):
    """Test that a restarted run plots the latest stored iteration."""
    adaptive_sampling_iterator.num_steps = 1
    adaptive_sampling_iterator.eval_log_likelihood = Mock(return_value=np.array([0.0, 0.0]))
    adaptive_sampling_iterator.model.initialize = Mock()
    adaptive_sampling_iterator.solving_iterator = Mock(spec=SequentialMonteCarloChopin)
    adaptive_sampling_iterator.solving_iterator.get_particles_and_weights.return_value = (
        np.array([[0.1, 0.2], [0.3, 0.4]]),
        np.array([0.5, 0.5]),
        np.array([0.0, 0.0]),
    )
    adaptive_sampling_iterator.choose_new_samples = Mock(return_value=np.array([[0.3, 0.4]]))
    # Restart after two iterations: write_results appends the first step of this run to them.
    num_previous_iterations = 2
    results = {"particles": [np.empty((2, 2))] * (num_previous_iterations + 1)}
    adaptive_sampling_iterator.write_results = Mock(return_value=(1.0, results))
    adaptive_sampling_iterator.visualization = Mock()

    adaptive_sampling_iterator.core_run()

    # The first step of this run is stored at index 2, not 0.
    adaptive_sampling_iterator.visualization.plot.assert_called_once_with(
        results,
        num_previous_iterations,
        adaptive_sampling_iterator.parameters,
        global_settings=adaptive_sampling_iterator.global_settings,
    )
