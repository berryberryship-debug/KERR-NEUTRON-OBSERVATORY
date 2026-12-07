import math

import numpy as np

from kno.probes.trajectories import (
    TrajectoryParameters,
    integrate_infall_probe,
    metric_norm,
    outer_horizon_radius,
)
from kno.spacetime.kerr_metric import KerrParameters, metric


MASS = 1.0
SPIN = 0.5
INITIAL_RADIUS = 10.0
HORIZON_MARGIN = 0.5


def make_kerr_metric(params):
    def metric_callback(position):
        return metric(
            float(position[1]),
            float(position[2]),
            params,
        )

    return metric_callback


def run_infall(step_size):
    kerr = KerrParameters(M=MASS, a=SPIN)
    metric_function = make_kerr_metric(kerr)

    position = np.array([
        0.0,
        INITIAL_RADIUS,
        math.pi / 2.0,
        0.0,
    ])

    initial_metric = metric_function(position)

    velocity = np.array([
        1.0 / np.sqrt(-initial_metric[0, 0]),
        0.0,
        0.0,
        0.0,
    ])

    horizon = outer_horizon_radius(MASS, SPIN)
    stop_radius = horizon + HORIZON_MARGIN

    parameters = TrajectoryParameters(
        step_size=step_size,
        steps=int(60.0 / step_size),
        derivative_step=1e-5,
        stop_radius=stop_radius,
        norm_tolerance=1e-7,
    )

    trajectory = integrate_infall_probe(
        initial_position=position,
        initial_velocity=velocity,
        metric_function=metric_function,
        mass=MASS,
        spin=SPIN,
        parameters=parameters,
    )

    terminal_norm = metric_norm(
        metric_function,
        trajectory.positions[-1],
        trajectory.velocities[-1],
    )

    return trajectory, stop_radius, terminal_norm


def test_infall_reaches_stop_radius():
    trajectory, stop_radius, _ = run_infall(0.0025)

    assert trajectory.status == "stop_radius_reached"
    assert trajectory.sample_count > 1
    assert np.isclose(
        trajectory.positions[-1, 1],
        stop_radius,
        atol=1e-12,
        rtol=0.0,
    )


def test_infall_terminal_normalization_converges():
    coarse, stop_coarse, norm_coarse = run_infall(0.005)
    fine, stop_fine, norm_fine = run_infall(0.0025)

    assert coarse.status == "stop_radius_reached"
    assert fine.status == "stop_radius_reached"
    assert stop_coarse == stop_fine

    assert np.isclose(
        coarse.positions[-1, 1],
        stop_coarse,
        atol=1e-12,
        rtol=0.0,
    )
    assert np.isclose(
        fine.positions[-1, 1],
        stop_fine,
        atol=1e-12,
        rtol=0.0,
    )

    coarse_error = abs(norm_coarse + 1.0)
    fine_error = abs(norm_fine + 1.0)

    assert np.isfinite(coarse_error)
    assert np.isfinite(fine_error)
    assert fine_error < coarse_error
    assert (
        fine.maximum_normalization_error
        < coarse.maximum_normalization_error
    )
