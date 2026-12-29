import numpy as np

import ctransition as c

I = np.eye(1)
A = c.AffineMap.reshape(1, 1)


def g(m, v=1):
    return c.GaussianMoments(np.array([float(m)]), I * v)


def run(x, y, v, nonlinear=False):
    return c.hierarchical_online_step(
        prev_param_belief=g(0, v - 1),
        upper_drift_belief=g(1, 0),
        upper_precision=I,
        upper_map=A,
        incoming_x=g(x).to_information(),
        incoming_y=g(y).to_information(),
        lower_precision=I,
        lower_map_fn=lambda t: c.AffineMap(np.array([[0.0, -(t[0] ** 2)]]), np.array([[[0.0], [2 * t[0]]]]))
        if nonlinear
        else A,
        observed_tail=np.ones(1) if nonlinear else None,
        linear_response=True,
        damping=1,
    ).parameter_belief.covariance.item()


try:
    run(0, 5, 2)
except ValueError as e:
    print(e)
    assert "Unstable" in str(e)
else:
    raise AssertionError
for args, expected in [((0.3, 3, 1000), 150.850544), ((0, 0.4, 2, True), 10)]:
    result = run(*args)
    print(args, result)
    np.testing.assert_allclose(result, expected, rtol=2e-6)
