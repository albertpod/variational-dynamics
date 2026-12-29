"""3D MuJoCo underactuated slung-payload gantry simulator and vectorized physical map.

Physical system:
  An overhead planar gantry carriage of known mass m_c = 1.0 kg translates along
  orthogonal X and Y rails at height z = 1.15 m under horizontal actuator commands
  u = (u_x, u_y) in [-u_max, u_max]^2. Suspended beneath the carriage by a 2-axis
  spherical gimbal is a payload of unknown mass m_p on a cable of unknown length L,
  driven by actuators of unknown force-to-drive gain kappa_u:

      theta = [log(m_p), log(L), log(kappa_u)]^T in R^3.

  State vector s_t in R^8:
      s_t = [q_x, q_y, alpha_x, alpha_y, v_x, v_y, omega_x, omega_y]^T.

  Sensors return noisy optical carriage/gimbal positions and noisy MEMS velocity/rate
  readings o_t ~ N(s_t, Sigma_obs). Mid-episode physical shifts (such as sub-payload
  release or actuator gain degradation) modify the live MuJoCo model parameters online.
"""

from __future__ import annotations

from collections.abc import Callable

from dataclasses import dataclass
import math
from typing import Mapping

import mujoco
import numpy as np

from ctransition import AffineMap


DT: float = 0.04
SUBSTEPS: int = 10  # RK4 at 0.004 s
CART_MASS: float = 1.0
RAIL_DAMPING: float = 1.4
PIVOT_DAMPING: float = 0.045
GRAVITY: float = 9.81
MAX_COMMAND: float = 12.0
SAFETY_SWING_DEG: float = 40.0

# Discrete-time transition discrepancy covariance (RK4 3D spherical gimbal vs local step)
PROCESS_COVARIANCE: np.ndarray = np.diag(
    [0.0005**2, 0.0005**2, 0.0010**2, 0.0010**2, 0.007**2, 0.007**2, 0.015**2, 0.015**2]
)
PROCESS_PRECISION: np.ndarray = np.diag(1.0 / np.diag(PROCESS_COVARIANCE))

# Nominal sensor noise standard deviations (optical encoders + MEMS velocity/rate sensors)
NOMINAL_OBS_SD: np.ndarray = np.array([0.006, 0.006, 0.014, 0.014, 0.075, 0.075, 0.18, 0.18], dtype=np.float64)

# Shared broad prior over theta = [log(m_p), log(L), log(kappa_u)] across all adaptive methods
PRIOR_THETA_MEAN: np.ndarray = np.log([0.85, 0.50, 0.85])
PRIOR_THETA_COV: np.ndarray = np.diag([0.80**2, 0.55**2, 0.85**2])
PARAMETER_RW_COV: np.ndarray = np.diag([0.055**2, 0.018**2, 0.045**2])


@dataclass(frozen=True)
class RegimeSpec:
    """Specification of a held-out or development physical evaluation regime."""

    name: str
    title: str
    payload_mass: float
    cable_length: float
    actuator_gain: float
    goal_xy: tuple[float, float]
    obs_noise_scale: float = 1.0
    shift_step: int | None = None
    post_payload_mass: float | None = None
    post_actuator_gain: float | None = None

    @property
    def obs_sd(self) -> np.ndarray:
        return NOMINAL_OBS_SD * self.obs_noise_scale

    def true_theta(self, step: int) -> np.ndarray:
        mp = self.payload_mass
        kap = self.actuator_gain
        if self.shift_step is not None and step >= self.shift_step:
            if self.post_payload_mass is not None:
                mp = self.post_payload_mass
            if self.post_actuator_gain is not None:
                kap = self.post_actuator_gain
        return np.log([mp, self.cable_length, kap])


BENCHMARK_REGIMES: Mapping[str, RegimeSpec] = {
    "heavy_precision": RegimeSpec(
        name="heavy_precision",
        title="Heavy payload & long cable",
        payload_mass=2.25,
        cable_length=0.56,
        actuator_gain=1.25,
        goal_xy=(0.66, 0.46),
    ),
    "fast_high_gain": RegimeSpec(
        name="fast_high_gain",
        title="Short fast cable & high unknown gain",
        payload_mass=0.42,
        cable_length=0.22,
        actuator_gain=2.95,
        goal_xy=(0.64, -0.44),
    ),
    "midflight_release": RegimeSpec(
        name="midflight_release",
        title="Mid-flight payload drop (2.15 -> 0.38 kg)",
        payload_mass=2.15,
        cable_length=0.32,
        actuator_gain=1.80,
        goal_xy=(0.65, 0.45),
        shift_step=75,
        post_payload_mass=0.38,
    ),
    "severe_noise_shift": RegimeSpec(
        name="severe_noise_shift",
        title="2x sensor noise + payload & actuator shift",
        payload_mass=1.90,
        cable_length=0.36,
        actuator_gain=1.95,
        goal_xy=(-0.62, 0.48),
        obs_noise_scale=2.0,
        shift_step=75,
        post_payload_mass=0.48,
        post_actuator_gain=1.15,
    ),
}


def build_gantry_xml(
    payload_mass: float,
    cable_length: float,
    actuator_gain: float,
    cart_damping: float = RAIL_DAMPING,
    pivot_damping: float = PIVOT_DAMPING,
) -> str:
    """Construct the 3D MuJoCo MJCF model string for the overhead slung-payload gantry."""
    timestep = DT / SUBSTEPS
    return f"""
<mujoco model="overhead_slung_gantry">
  <option timestep="{timestep:.5f}" integrator="RK4" gravity="0 0 -{GRAVITY:.4f}"/>
  <worldbody>
    <light pos="0.5 -0.8 2.4" dir="-0.15 0.3 -1" diffuse="0.9 0.9 0.95"/>
    <geom name="floor" type="plane" size="2.5 2.5 0.05" pos="0 0 0" rgba="0.10 0.12 0.16 1"/>
    <body name="carriage" pos="0 0 1.15">
      <joint name="jx" type="slide" axis="1 0 0" damping="{cart_damping:.5f}"/>
      <joint name="jy" type="slide" axis="0 1 0" damping="{cart_damping:.5f}"/>
      <inertial pos="0 0 0" mass="{CART_MASS:.5f}" diaginertia="0.01 0.01 0.01"/>
      <geom name="cart_box" type="box" size="0.07 0.07 0.035" rgba="0.22 0.58 0.92 1"/>
      <body name="pendulum" pos="0 0 0">
        <joint name="ax" type="hinge" axis="0 -1 0" damping="{pivot_damping:.5f}"/>
        <joint name="ay" type="hinge" axis="1 0 0" damping="{pivot_damping:.5f}"/>
        <inertial pos="0 0 0" mass="0.001" diaginertia="1e-6 1e-6 1e-6"/>
        <geom name="cable" type="capsule" fromto="0 0 0 0 0 -{cable_length:.5f}" size="0.006" rgba="0.78 0.82 0.88 1" mass="0.001"/>
        <body name="payload" pos="0 0 -{cable_length:.5f}">
          <inertial pos="0 0 0" mass="{payload_mass:.5f}" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="payload_sphere" type="sphere" size="0.048" rgba="0.96 0.48 0.20 1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <general name="fx" joint="jx" gear="{actuator_gain:.5f}" ctrllimited="true" ctrlrange="-{MAX_COMMAND:.2f} {MAX_COMMAND:.2f}"/>
    <general name="fy" joint="jy" gear="{actuator_gain:.5f}" ctrllimited="true" ctrlrange="-{MAX_COMMAND:.2f} {MAX_COMMAND:.2f}"/>
  </actuator>
</mujoco>
"""


class GantryEnvironment:
    """3D MuJoCo slung-payload gantry simulator with online physical regime shifts."""

    def __init__(self, regime: RegimeSpec, seed: int) -> None:
        self.regime = regime
        self.rng = np.random.default_rng(seed)
        xml = build_gantry_xml(
            payload_mass=regime.payload_mass,
            cable_length=regime.cable_length,
            actuator_gain=regime.actuator_gain,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.payload_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "payload")
        self.carriage_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "carriage")
        self.step_index = 0

        # Small random initial jitter at reset so seeds differ physically as well as in sensor noise
        self.data.qpos[:2] = self.rng.normal(scale=0.008, size=2)
        self.data.qpos[2:4] = self.rng.normal(scale=0.015, size=2)
        self.data.qvel[:4] = self.rng.normal(scale=0.015, size=4)
        mujoco.mj_forward(self.model, self.data)

    def true_state(self) -> np.ndarray:
        return np.concatenate([self.data.qpos[:4], self.data.qvel[:4]]).copy()

    def observe(self) -> np.ndarray:
        return self.true_state() + self.rng.normal(scale=self.regime.obs_sd)

    def payload_xyz(self) -> np.ndarray:
        return self.data.body(self.payload_body_id).xpos.copy()

    def carriage_xyz(self) -> np.ndarray:
        return self.data.body(self.carriage_body_id).xpos.copy()

    def payload_xy_speed(self) -> float:
        # Exact 3D world linear velocity of payload center of mass via finite substep or Jacobian
        vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.payload_body_id, vel6, 0
        )
        # In MuJoCo mj_objectVelocity: vel6[:3] is rotational, vel6[3:] is translational!
        return float(np.linalg.norm(vel6[3:5]))

    def swing_degrees(self) -> float:
        # Exact 3D tilt angle of cable away from vertical -Z!
        cart_p = self.carriage_xyz()
        pay_p = self.payload_xyz()
        vec = pay_p - cart_p
        cos_ang = np.clip(-vec[2] / max(1e-9, float(np.linalg.norm(vec))), -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_ang)))

    def step(self, command: np.ndarray, *, on_substep: Callable[[mujoco.MjData], None] | None = None) -> np.ndarray:
        if self.regime.shift_step is not None and self.step_index == self.regime.shift_step:
            if self.regime.post_payload_mass is not None:
                self.model.body_mass[self.payload_body_id] = self.regime.post_payload_mass
            if self.regime.post_actuator_gain is not None:
                self.model.actuator_gear[0, 0] = self.regime.post_actuator_gain
                self.model.actuator_gear[1, 0] = self.regime.post_actuator_gain
            # mj_setConst performs reference-pose kinematics in its data argument.
            mujoco.mj_setConst(self.model, mujoco.MjData(self.model))
            mujoco.mj_forward(self.model, self.data)

        u = np.clip(np.asarray(command, dtype=np.float64), -MAX_COMMAND, MAX_COMMAND)
        self.data.ctrl[:] = u
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            if on_substep is not None:
                on_substep(self.data)
        mujoco.mj_forward(self.model, self.data)
        self.step_index += 1
        return self.observe()


def batch_nonlinear_dynamics(
    states: np.ndarray,
    actions: np.ndarray,
    thetas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fully vectorized batch evaluation of (next_states, A, B) for shapes (N, 8), (N, 2), (N, 3)."""
    st = np.atleast_2d(np.asarray(states, dtype=np.float64))
    ac = np.atleast_2d(np.asarray(actions, dtype=np.float64))
    th = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
    n = st.shape[0]
    if th.shape[0] == 1 and n > 1:
        th = np.repeat(th, n, axis=0)
    if st.shape[0] == 1 and th.shape[0] > 1:
        n = th.shape[0]
        st = np.repeat(st, n, axis=0)
        ac = np.repeat(ac, n, axis=0)

    m_p = np.exp(th[:, 0:1])    # (N, 1)
    L = np.exp(th[:, 1:2])      # (N, 1)
    kappa = np.exp(th[:, 2:3])  # (N, 1)
    m_c, d_c, d_p, g = CART_MASS, RAIL_DAMPING, PIVOT_DAMPING, GRAVITY

    q = st[:, 0:2]
    a = st[:, 2:4]
    v = st[:, 4:6]
    w = st[:, 6:8]
    u = ac[:, 0:2]

    sa = np.sin(a)
    ca = np.cos(a)
    denom = m_c + m_p * (sa * sa)
    num_v = kappa * u - d_c * v + m_p * g * sa * ca + m_p * L * (w * w) * sa + (d_p / L) * ca * w
    acc_v = num_v / denom
    acc_w = (-ca * acc_v - g * sa - (d_p / (m_p * L)) * w) / L

    v_next = v + DT * acc_v
    w_next = w + DT * acc_w
    q_next = q + 0.5 * DT * (v + v_next)
    a_next = a + 0.5 * DT * (w + w_next)
    next_s = np.concatenate([q_next, a_next, v_next, w_next], axis=1)

    d_denom_da = 2.0 * m_p * sa * ca
    d_numv_da = m_p * g * (ca * ca - sa * sa) + m_p * L * (w * w) * ca - (d_p / L) * sa * w
    dv_da = (d_numv_da * denom - num_v * d_denom_da) / (denom * denom)
    dv_dv = -d_c / denom
    dv_dw = (2.0 * m_p * L * w * sa + (d_p / L) * ca) / denom
    dv_du = kappa / denom

    dw_da = (sa * acc_v - ca * dv_da - g * ca) / L
    dw_dv = (-ca * dv_dv) / L
    dw_dw = (-ca * dv_dw - d_p / (m_p * L)) / L
    dw_du = (-ca * dv_du) / L

    A = np.zeros((n, 8, 8), dtype=np.float64)
    B = np.zeros((n, 8, 2), dtype=np.float64)

    for axis in (0, 1):
        qi, ai, vi, wi = axis, 2 + axis, 4 + axis, 6 + axis
        A[:, vi, ai] = DT * dv_da[:, axis]
        A[:, vi, vi] = 1.0 + DT * dv_dv[:, axis]
        A[:, vi, wi] = DT * dv_dw[:, axis]

        A[:, wi, ai] = DT * dw_da[:, axis]
        A[:, wi, vi] = DT * dw_dv[:, axis]
        A[:, wi, wi] = 1.0 + DT * dw_dw[:, axis]

        A[:, qi, qi] = 1.0
        A[:, qi, vi] = 0.5 * DT * (1.0 + A[:, vi, vi])
        A[:, qi, ai] = 0.5 * DT * A[:, vi, ai]
        A[:, qi, wi] = 0.5 * DT * A[:, vi, wi]

        A[:, ai, ai] = 1.0 + 0.5 * DT * A[:, wi, ai]
        A[:, ai, wi] = 0.5 * DT * (1.0 + A[:, wi, wi])
        A[:, ai, vi] = 0.5 * DT * A[:, wi, vi]

        B[:, vi, axis] = DT * dv_du[:, axis]
        B[:, qi, axis] = 0.5 * DT * DT * dv_du[:, axis]
        B[:, wi, axis] = DT * dw_du[:, axis]
        B[:, ai, axis] = 0.5 * DT * DT * dw_du[:, axis]

    return next_s, A, B


def single_step_predict(state: np.ndarray, action: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Fast scalar 8D midpoint state propagation without Jacobian matrix allocations."""
    m_p = math.exp(float(theta[0]))
    L = math.exp(float(theta[1]))
    kappa = math.exp(float(theta[2]))
    m_c, d_c, d_p, g = CART_MASS, RAIL_DAMPING, PIVOT_DAMPING, GRAVITY

    qx, qy, ax, ay, vx, vy, wx, wy = (
        float(np.clip(state[0], -20.0, 20.0)),
        float(np.clip(state[1], -20.0, 20.0)),
        float(np.clip(state[2], -25.0, 25.0)),
        float(np.clip(state[3], -25.0, 25.0)),
        float(np.clip(state[4], -30.0, 30.0)),
        float(np.clip(state[5], -30.0, 30.0)),
        float(np.clip(state[6], -40.0, 40.0)),
        float(np.clip(state[7], -40.0, 40.0)),
    )
    ux, uy = float(action[0]), float(action[1])

    sax, cax = math.sin(ax), math.cos(ax)
    den_x = m_c + m_p * sax * sax
    av_x = (kappa * ux - d_c * vx + m_p * g * sax * cax + m_p * L * wx * wx * sax + (d_p / L) * cax * wx) / den_x
    aw_x = (-cax * av_x - g * sax - (d_p / (m_p * L)) * wx) / L

    say, cay = math.sin(ay), math.cos(ay)
    den_y = m_c + m_p * say * say
    av_y = (kappa * uy - d_c * vy + m_p * g * say * cay + m_p * L * wy * wy * say + (d_p / L) * cay * wy) / den_y
    aw_y = (-cay * av_y - g * say - (d_p / (m_p * L)) * wy) / L

    vx_n = vx + DT * av_x
    vy_n = vy + DT * av_y
    wx_n = wx + DT * aw_x
    wy_n = wy + DT * aw_y
    return np.array(
        [
            qx + 0.5 * DT * (vx + vx_n),
            qy + 0.5 * DT * (vy + vy_n),
            ax + 0.5 * DT * (wx + wx_n),
            ay + 0.5 * DT * (wy + wy_n),
            vx_n,
            vy_n,
            wx_n,
            wy_n,
        ],
        dtype=np.float64,
    )


def local_affine_map(anchor_state: np.ndarray, anchor_action: np.ndarray, theta_hat: np.ndarray, fd_step: float = 1e-5) -> AffineMap:
    """Fast single-call vectorized AffineMap K(theta) on [s_t; u_t; 1] in R^{11} -> R^8."""
    th0 = np.asarray(theta_hat, dtype=np.float64)
    # Build 7 parameter points: [th0, th0+e0, th0-e0, th0+e1, th0-e1, th0+e2, th0-e2]
    steps = fd_step * (1.0 + np.abs(th0))
    eye = np.diag(steps)
    thetas = np.vstack([th0[None, :], th0 + eye, th0 - eye])  # (7, 3)

    f_vals, a_mats, b_mats = batch_nonlinear_dynamics(anchor_state[None, :], anchor_action[None, :], thetas)
    c_vecs = f_vals - np.einsum("nij,j->ni", a_mats, anchor_state) - np.einsum("niu,u->ni", b_mats, anchor_action)
    k_all = np.concatenate([a_mats, b_mats, c_vecs[:, :, None]], axis=2)  # (7, 8, 11)

    k_hat = k_all[0]
    f_jac = (k_all[1:4] - k_all[4:7]) / (2.0 * steps[:, None, None])  # (3, 8, 11)
    jacobians = np.transpose(f_jac, (1, 2, 0))  # (8, 11, 3)
    offset = k_hat - np.einsum("ikl,l->ik", jacobians, th0)
    return AffineMap(offset=offset, jacobians=jacobians)


def horizon_affine_maps(states: np.ndarray, actions: np.ndarray, theta_hat: np.ndarray, fd_step: float = 1e-5) -> list[AffineMap]:
    """Vectorized construction of all H AffineMaps across an entire planning rollout in ONE batch call."""
    h_len = len(actions)
    th0 = np.asarray(theta_hat, dtype=np.float64)
    steps = fd_step * (1.0 + np.abs(th0))
    eye = np.diag(steps)
    th_7 = np.vstack([th0[None, :], th0 + eye, th0 - eye])  # (7, 3)

    # Tile (7, H) -> 7*H batch!
    st_batch = np.tile(states[:h_len], (7, 1))
    ac_batch = np.tile(actions, (7, 1))
    th_batch = np.repeat(th_7, h_len, axis=0)

    f_vals, a_mats, b_mats = batch_nonlinear_dynamics(st_batch, ac_batch, th_batch)
    c_vecs = f_vals - np.einsum("nij,nj->ni", a_mats, st_batch) - np.einsum("niu,nu->ni", b_mats, ac_batch)
    k_all = np.concatenate([a_mats, b_mats, c_vecs[:, :, None]], axis=2).reshape(7, h_len, 8, 11)

    k_hat = k_all[0]  # (H, 8, 11)
    f_jac = (k_all[1:4] - k_all[4:7]) / (2.0 * steps[:, None, None, None])  # (3, H, 8, 11)
    jacs = np.transpose(f_jac, (1, 2, 3, 0))  # (H, 8, 11, 3)
    offsets = k_hat - np.einsum("hikl,l->hik", jacs, th0)
    return [AffineMap(offset=offsets[t], jacobians=jacs[t]) for t in range(h_len)]
