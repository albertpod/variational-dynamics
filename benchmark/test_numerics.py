"""Focused numerical regressions for the standalone inference and control APIs."""

import unittest

import numpy as np

from ctransition.calibration import converge_point_map, linear_response_covariance
from ctransition.control import backward_control_messages, expected_controlled_transition
from ctransition.messages import (
    EndpointBeliefs,
    precision_message,
    predictive_moments,
    structured_backward_message,
)
from ctransition.types import (
    AffineMap,
    CanonicalWishartMessage,
    GaussianInformation,
    GaussianMoments,
    WishartBelief,
)


class NumericalTests(unittest.TestCase):
    def test_callbacks(self):
        for center in (True, False):
            for bad in (np.array([np.nan]), np.zeros(2), 0.0):

                def sweep(x):
                    return (bad if (x[0] == 0) == center else np.zeros(1)), np.eye(1)

                with self.assertRaises(ValueError):
                    linear_response_covariance(sweep, np.zeros(1))
        for key in ("stationarity_tol", "fd_step", "max_relative_skew"):
            for value in (np.nan, np.inf, 0.0, -1.0):
                with self.assertRaises(ValueError):
                    linear_response_covariance(lambda x: (x * 0, np.eye(1)), np.zeros(1), **{key: value})
        with self.assertRaises(ValueError):
            converge_point_map(lambda x: (x, np.eye(1)), np.zeros(2))

    def test_singletons(self):
        x = GaussianMoments([0], [[1]])
        with self.assertRaises(ValueError):
            predictive_moments(x, x, np.eye(1), AffineMap(np.zeros((2, 1)), np.zeros((2, 1, 1))))
        with self.assertRaises(ValueError):
            WishartBelief(3, np.eye(2)).update(CanonicalWishartMessage(1, np.eye(1)))
        with self.assertRaises(ValueError):
            expected_controlled_transition(AffineMap.reshape(2, 3), np.zeros(6), np.eye(6), np.eye(1), 2, 1)

    def test_extreme_scales(self):
        m = np.array([1e8])
        endpoints = EndpointBeliefs(m, m, np.eye(1), np.eye(1), np.zeros((1, 1)))
        param = GaussianMoments([1], [[0]])
        rate = precision_message(endpoints, param, AffineMap.reshape(1, 1)).rate
        np.testing.assert_equal(rate, [[2.0]])
        msg = structured_backward_message(
            GaussianInformation([3], [[1]]),
            param,
            [[1e16]],
            AffineMap([[1, 2]], np.zeros((1, 2, 1))),
            observed_tail=np.ones(1),
        )
        np.testing.assert_allclose(msg.precision, [[1]])
        np.testing.assert_allclose(msg.natural, [1])

    def test_singular_future(self):
        for a, n, terminal in ((1, 1, 0), (0, 2, 1)):
            step = expected_controlled_transition(AffineMap.reshape(1, 2), [a, 1], np.zeros((2, 2)), [[1]], 1, 1)
            policies = backward_control_messages(
                [step] * n,
                np.zeros((n, 1)),
                np.zeros((n, 1, 1)),
                np.ones((n, 1)),
                np.ones((n, 1, 1)),
                [3],
                [[terminal]],
            )
            np.testing.assert_allclose(policies[0].covariance, [[1]])
            np.testing.assert_allclose(policies[0].feedback, [[0]])
            np.testing.assert_allclose(policies[0].feedforward, [1])

    def test_dense_rank_one(self):
        model = AffineMap([[1, 0, 1], [0, 1, 0]], np.zeros((2, 3, 1)))
        step = expected_controlled_transition(model, [0], [[0]], np.eye(2), 2, 1)
        (policy,) = backward_control_messages(
            [step], [[0, 0]], [np.eye(2)], [[0]], [[[1]]], [3, 0], np.full((2, 2), 2.0)
        )
        # Summed state has noise variance two and target precision two.
        np.testing.assert_allclose(policy.covariance, [[5 / 7]])
        np.testing.assert_allclose(policy.feedback, [[-2 / 7, -2 / 7]])
        np.testing.assert_allclose(policy.feedforward, [6 / 7])

    def test_partial_terminal(self):
        # Only coordinate one is priced. Its action coefficient has variance one.
        f = np.zeros((2, 4, 1))
        f[0, 2, 0] = 1
        model = AffineMap([[1, 0, 1, 1], [0, 1, 1, 0]], f)
        for convolved, precision in ((False, 2.5), (True, 2.0)):
            step = expected_controlled_transition(
                model, [0], [[1]], np.eye(2), 2, 1, has_constant_feature=True, value_convolved=convolved
            )
            (policy,) = backward_control_messages(
                [step], [[0, 0]], [np.eye(2)], [[0]], [[[1]]], [3, 9], np.diag([1, 0])
            )
            np.testing.assert_allclose(policy.covariance, [[1 / precision]])
            np.testing.assert_allclose(policy.feedback, [[-0.5 / precision, 0]])
            np.testing.assert_allclose(policy.feedforward, [1 / precision])


if __name__ == "__main__":
    unittest.main()
