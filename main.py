import argparse
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt


@dataclass
class SimConfig:
    dt: float = 0.01
    catch_radius: float = 0.05

    u: float = 1.0  # target drift speed
    v: float = 2.0  # pursuer speed

    # strength of the target's random wandering (diffusion coefficient)
    brownian_scale: float = 0.6
    seed: int = 0

    # initial positions
    target_start: tuple = (0.0, 0.0)
    pursuer_start: tuple = (30.0, 0.0)

    # give up after this many simulated seconds so the loop can't hang
    max_time: float = 200.0


@dataclass
class SimResult:
    target_hist: np.ndarray
    pursuer_hist: np.ndarray
    times: np.ndarray
    distances: np.ndarray  # pursuer-target separation at each step
    caught: bool
    catch_time: float


def simulate(config: SimConfig = SimConfig()) -> SimResult:
    rng = np.random.default_rng(config.seed)

    # target drifts along +y but wanders via Brownian motion (see loop below)
    T_vel = np.array([0.0, config.u])

    T = np.array(config.target_start, dtype=float)
    P = np.array(config.pursuer_start, dtype=float)

    T_hist = [T.copy()]
    P_hist = [P.copy()]
    times = [0.0]

    t = 0.0
    while np.linalg.norm(T - P) > config.catch_radius and t < config.max_time:
        # target = upward drift + Brownian random walk. the sqrt(dt) factor is
        # the proper Wiener increment so the wandering is resolution-independent.
        T += T_vel * config.dt + config.brownian_scale * np.sqrt(config.dt) * rng.standard_normal(2)

        # aim at where the target will be, not where it is now (lead pursuit).
        # estimate time-to-intercept as range / pursuer speed, so the lead
        # shrinks to zero as the pursuer closes in and capture stays guaranteed.
        range_to_target = np.linalg.norm(T - P)
        aim = T + T_vel * (range_to_target / config.v)
        P += config.v * (aim - P) / np.linalg.norm(aim - P) * config.dt

        T_hist.append(T.copy())
        P_hist.append(P.copy())

        t += config.dt
        times.append(t)

    target_hist = np.array(T_hist)
    pursuer_hist = np.array(P_hist)

    caught = np.linalg.norm(T - P) <= config.catch_radius
    return SimResult(
        target_hist=target_hist,
        pursuer_hist=pursuer_hist,
        times=np.array(times),
        distances=np.linalg.norm(target_hist - pursuer_hist, axis=1),
        caught=caught,
        catch_time=t,
    )


def parse_args(argv=None) -> argparse.Namespace:
    defaults = SimConfig()
    parser = argparse.ArgumentParser(description="Radiodrome pursuit-curve simulation.")

    parser.add_argument("--dt", type=float, default=defaults.dt, help="integration timestep")
    parser.add_argument("--catch-radius", type=float, default=defaults.catch_radius,
                        help="capture distance")
    parser.add_argument("--target-speed", type=float, default=defaults.u,
                        help="target drift speed (u)")
    parser.add_argument("--pursuer-speed", type=float, default=defaults.v,
                        help="pursuer speed (v)")
    parser.add_argument("--brownian-scale", type=float, default=defaults.brownian_scale,
                        help="target random-walk diffusion coefficient")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="RNG seed")

    parser.add_argument("--save", metavar="PATH", default=None,
                        help="write the figure to PATH instead of only showing it")
    parser.add_argument("--no-show", action="store_true",
                        help="don't open an interactive window (useful with --save)")

    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> SimConfig:
    return SimConfig(
        dt=args.dt,
        catch_radius=args.catch_radius,
        u=args.target_speed,
        v=args.pursuer_speed,
        brownian_scale=args.brownian_scale,
        seed=args.seed,
    )


def make_figure(result: SimResult, config: SimConfig):
    fig, (ax_traj, ax_dist) = plt.subplots(1, 2, figsize=(11, 5))

    ax_traj.plot(result.target_hist[:, 0], result.target_hist[:, 1], label="Target")
    ax_traj.plot(result.pursuer_hist[:, 0], result.pursuer_hist[:, 1], label="Pursuer")
    ax_traj.set_title("Trajectories")
    ax_traj.set_xlabel("x")
    ax_traj.set_ylabel("y")
    ax_traj.axis("equal")
    ax_traj.legend()

    ax_dist.plot(result.times, result.distances, color="tab:red")
    ax_dist.axhline(config.catch_radius, color="gray", linestyle="--", label="catch radius")
    ax_dist.set_title("Distance to target")
    ax_dist.set_xlabel("time")
    ax_dist.set_ylabel("distance")
    ax_dist.legend()

    fig.tight_layout()
    return fig


def main(argv=None):
    args = parse_args(argv)
    config = config_from_args(args)
    result = simulate(config)

    np.set_printoptions(suppress=True, precision=3)
    if result.caught:
        print(f"Caught at: {result.pursuer_hist[-1]}")
        print(f"Time taken: {result.catch_time}")
    else:
        print(f"Target escaped (ran for {result.catch_time}s without capture)")

    # plot trajectories alongside the closing distance over time
    make_figure(result, config)

    if args.save:
        plt.savefig(args.save, dpi=120)
        print(f"Saved figure to {args.save}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
