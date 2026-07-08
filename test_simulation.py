import pytest

from main import SimConfig, simulate


def test_pure_pursuit_matches_closed_form_capture_time():
    # Classic pursuit curve: the target starts at the origin moving straight
    # up at speed u, the pursuer starts at distance d on the x-axis at speed
    # v > u and always aims directly at the target's current position. The
    # capture time has the closed form t = d * v / (v**2 - u**2), independent
    # of our implementation. With d=30, v=2, u=1 that is exactly 20.
    config = SimConfig(strategy="pure", brownian_scale=0.0, dt=0.001)
    result = simulate(config)

    assert result.caught
    assert result.catch_time == pytest.approx(20.0, abs=0.05)
