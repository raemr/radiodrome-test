import numpy as np
import pytest

from main import SimConfig, simulate


def test_pure_pursuit_matches_closed_form_capture_time():
    # Classic pursuit curve: the target starts at the origin moving straight
    # up at speed u, the pursuer starts at distance d on the x-axis at speed
    # v > u and always aims directly at the target's current position. The
    # capture time has the closed form t = d * v / (v**2 - u**2), independent
    # of our implementation. With d=30, v=2, u=1 that is exactly 20. This is
    # the classic passive-target curve, so fleeing and wander are disabled.
    config = SimConfig(strategy="pure", brownian_scale=0.0, flee_gain=0.0, dt=0.001)
    result = simulate(config)

    assert result.caught
    assert result.catch_time == pytest.approx(20.0, abs=0.05)


def test_unseeded_runs_produce_different_wander():
    # With no seed pinned, each run should explore its own random walk.
    # Otherwise the "random" target traces the identical path every run.
    r1 = simulate(SimConfig())
    r2 = simulate(SimConfig())

    assert not np.array_equal(r1.target_hist, r2.target_hist)


def test_explicit_seed_is_reproducible():
    # Pinning a seed must reproduce the exact same run, so results stay
    # shareable and debuggable.
    a = simulate(SimConfig(seed=7))
    b = simulate(SimConfig(seed=7))

    assert np.array_equal(a.target_hist, b.target_hist)
    assert a.catch_time == b.catch_time
