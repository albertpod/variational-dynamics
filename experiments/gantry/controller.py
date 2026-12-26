"""Trajectory-relinearized Gaussian message-passing controller for 3D slung-payload transport."""

from __future__ import annotations

import numpy as np

from ctransition import (
    GaussianMoments,
    backward_control_messages,
    expected_controlled_transition,
)
from experiments.gantry.physics import (
    MAX_COMMAND,
    PROCESS_COVARIANCE,
    horizon_affine_maps,
    single_step_predict,
)


class UncertaintyAwareMPC:
    """Receding-horizon Gaussian message-passing controller with optional epistemic caution.

    Uses `ctransition.expected_controlled_transition` and `ctransition.backward_control_messages`
    directly across a finite planning horizon with trajectory relinearization.
    No learned policy prior or sampling optimizer is used.
    """

    def __init__(
        self,
        goal_xy: tuple[float, float] | np.ndarray,
        *,
        horizon: int = 30,
        relinearizations: int = 2,
        u_max: float = MAX_COMMAND,
    ) -> None:
        self.goal_xy = np.asarray(goal_xy, dtype=np.float64)
        self.target = np.r_[self.goal_xy, np.zeros(6, dtype=np.float64)]
        self.horizon = horizon
        self.relinearizations = relinearizations
        self.u_max = u_max

        self.q_stage = np.diag([420.0, 420.0, 440.0, 440.0, 32.0, 32.0, 26.0, 26.0])
        self.q_term = np.diag([2800.0, 2800.0, 1500.0, 1500.0, 190.0, 190.0, 110.0, 110.0])
        self.r_act = np.diag([0.16, 0.16])

        self._s_targets = np.tile(self.target, (horizon, 1))
        self._s_precs = np.tile(self.q_stage, (horizon, 1, 1))
        self._a_targets = np.zeros((horizon, 2), dtype=np.float64)
        self._a_precs = np.tile(self.r_act, (horizon, 1, 1))
        self.warm_plan = np.zeros((horizon, 2), dtype=np.float64)

    def rollout(self, state0: np.ndarray, plan: np.ndarray, theta: np.ndarray) -> np.ndarray:
        states = np.zeros((self.horizon + 1, 8), dtype=np.float64)
        states[0] = state0
        for t in range(self.horizon):
            states[t + 1] = single_step_predict(states[t], plan[t], theta)
        return states

    def nominal_cost(self, states: np.ndarray, plan: np.ndarray) -> float:
        err = states[:-1] - self.target
        term = states[-1] - self.target
        return float(
            np.einsum("ti,ij,tj->", err, self.q_stage, err)
            + term @ self.q_term @ term
            + np.einsum("ti,ij,tj->", plan, self.r_act, plan)
        )

    def action(
        self,
        state_mean: np.ndarray,
        param_belief: GaussianMoments,
        *,
        include_parameter_uncertainty: bool = True,
    ) -> np.ndarray:
        plan = self.warm_plan.copy()
        states = self.rollout(state_mean, plan, param_belief.mean)
        best_cost = self.nominal_cost(states, plan)

        zero_plan = np.zeros_like(plan)
        zero_states = self.rollout(state_mean, zero_plan, param_belief.mean)
        zero_cost = self.nominal_cost(zero_states, zero_plan)
        if zero_cost < best_cost:
            plan, states = zero_plan, zero_states

        for _ in range(self.relinearizations):
            maps = horizon_affine_maps(states, plan, param_belief.mean)
            steps = [
                expected_controlled_transition(
                    maps[t],
                    param_belief.mean,
                    param_belief.covariance,
                    PROCESS_COVARIANCE,
                    state_dim=8,
                    action_dim=2,
                    has_constant_feature=True,
                    include_parameter_uncertainty=include_parameter_uncertainty,
                    value_convolved=True,
                )
                for t in range(self.horizon)
            ]
            policies = backward_control_messages(
                steps,
                self._s_targets,
                self._s_precs,
                self._a_targets,
                self._a_precs,
                self.target,
                self.q_term,
            )
            candidate = np.zeros_like(plan)
            curr = state_mean.copy()
            for t, policy in enumerate(policies):
                u_t = np.clip(0.3 * plan[t] + 0.7 * policy.mean_action(curr), -self.u_max, self.u_max)
                candidate[t] = u_t
                curr = single_step_predict(curr, u_t, param_belief.mean)
            plan = candidate
            states = self.rollout(state_mean, plan, param_belief.mean)

        self.warm_plan = np.vstack([plan[1:], plan[-1:]])
        return plan[0].copy()
