import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


@dataclass
class SimConfig:
    dt: float = 0.01
    catch_radius: float = 0.05

    u: float = 1.0  # target drift speed
    v: float = 2.0  # pursuer speed

    # strength of the target's random wandering (diffusion coefficient)
    brownian_scale: float = 0.6
    # how hard the target actively flees directly away from the pursuer.
    # kept below (v - u) so the pursuer can still run it down.
    flee_gain: float = 0.5
    # None draws a fresh random walk each run; set an int to reproduce one
    seed: Optional[int] = None

    # "lead" aims ahead of the target; "pure" aims at its current position
    strategy: str = "lead"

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


def step_states(config: SimConfig):
    """Yield (t, target_pos, pursuer_pos) for each step, starting from the
    initial state, until capture or max_time. This is the single source of
    truth for the physics; both simulate() and the live animation consume it.
    """
    rng = np.random.default_rng(config.seed)

    # target drifts along +y but wanders via Brownian motion (see loop below)
    T_vel = np.array([0.0, config.u])

    T = np.array(config.target_start, dtype=float)
    P = np.array(config.pursuer_start, dtype=float)

    t = 0.0
    yield t, T.copy(), P.copy()

    while np.linalg.norm(T - P) > config.catch_radius and t < config.max_time:
        # target motion = upward drift + a flee heuristic that pushes it
        # directly away from the pursuer + a Brownian random walk. the sqrt(dt)
        # factor is the proper Wiener increment (resolution-independent).
        away = T - P
        away /= np.linalg.norm(away)
        target_vel = T_vel + config.flee_gain * away
        T += target_vel * config.dt + config.brownian_scale * np.sqrt(config.dt) * rng.standard_normal(2)

        if config.strategy == "pure":
            # pure pursuit: always steer straight at the target's current spot
            aim = T
        else:
            # aim at where the target will be, not where it is now (lead pursuit).
            # estimate time-to-intercept as range / pursuer speed, so the lead
            # shrinks to zero as the pursuer closes in and capture stays guaranteed.
            range_to_target = np.linalg.norm(T - P)
            aim = T + T_vel * (range_to_target / config.v)
        P += config.v * (aim - P) / np.linalg.norm(aim - P) * config.dt

        t += config.dt
        yield t, T.copy(), P.copy()


def _result_from_history(times, T_hist, P_hist, config) -> SimResult:
    target_hist = np.array(T_hist)
    pursuer_hist = np.array(P_hist)

    caught = np.linalg.norm(target_hist[-1] - pursuer_hist[-1]) <= config.catch_radius
    return SimResult(
        target_hist=target_hist,
        pursuer_hist=pursuer_hist,
        times=np.array(times),
        distances=np.linalg.norm(target_hist - pursuer_hist, axis=1),
        caught=caught,
        catch_time=times[-1],
    )


def simulate(config: SimConfig = SimConfig()) -> SimResult:
    times, T_hist, P_hist = [], [], []
    for t, T, P in step_states(config):
        times.append(t)
        T_hist.append(T)
        P_hist.append(P)
    return _result_from_history(times, T_hist, P_hist, config)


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
    parser.add_argument("--flee-gain", type=float, default=defaults.flee_gain,
                        help="how hard the target flees away from the pursuer (0 disables)")
    parser.add_argument("--seed", type=int, default=defaults.seed,
                        help="RNG seed; omit for a fresh random run each time")

    parser.add_argument("--save", metavar="PATH", default=None,
                        help="write the figure to PATH instead of only showing it")
    parser.add_argument("--no-show", action="store_true",
                        help="don't open an interactive window (useful with --save)")

    parser.add_argument("--live", action="store_true",
                        help="animate the pursuit in real time instead of computing it all up front")
    parser.add_argument("--fps", type=float, default=60.0,
                        help="live-mode redraw rate; lower is slower and easier to watch")
    parser.add_argument("--frame-skip", type=int, default=4,
                        help="live-mode: advance this many sim steps between redraws")

    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> SimConfig:
    return SimConfig(
        dt=args.dt,
        catch_radius=args.catch_radius,
        u=args.target_speed,
        v=args.pursuer_speed,
        brownian_scale=args.brownian_scale,
        flee_gain=args.flee_gain,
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


def animate_live(config: SimConfig, fps: float = 60.0, frame_skip: int = 4):
    """Play the pursuit back as a real-time animation so you can watch it
    unfold. The run is computed up front (that part is fast) and then drawn
    frame by frame via FuncAnimation, which drives the GUI event loop
    reliably across backends - a manual plt.pause() loop does not repaint
    dependably on the macOS backend. Returns (result, anim); keep a reference
    to anim alive until the figure is shown or the animation is garbage
    collected before it plays.
    """
    times, T_hist, P_hist = [], [], []
    for t, T, P in step_states(config):
        times.append(t)
        T_hist.append(T)
        P_hist.append(P)
    result = _result_from_history(times, T_hist, P_hist, config)

    target_hist = result.target_hist
    pursuer_hist = result.pursuer_hist
    times = result.times
    dists = result.distances

    fig, (ax_traj, ax_dist) = plt.subplots(1, 2, figsize=(11, 5))

    # fix the axis limits from the full run so the view doesn't jump around
    all_x = np.concatenate([target_hist[:, 0], pursuer_hist[:, 0]])
    all_y = np.concatenate([target_hist[:, 1], pursuer_hist[:, 1]])
    pad_x = 0.05 * (all_x.max() - all_x.min() + 1e-9)
    pad_y = 0.05 * (all_y.max() - all_y.min() + 1e-9)
    ax_traj.set_xlim(all_x.min() - pad_x, all_x.max() + pad_x)
    ax_traj.set_ylim(all_y.min() - pad_y, all_y.max() + pad_y)
    ax_traj.set_aspect("equal")
    ax_traj.set_title("Trajectories")
    ax_traj.set_xlabel("x")
    ax_traj.set_ylabel("y")

    target_line, = ax_traj.plot([], [], label="Target")
    pursuer_line, = ax_traj.plot([], [], label="Pursuer")
    target_dot, = ax_traj.plot([], [], "o", color=target_line.get_color())
    pursuer_dot, = ax_traj.plot([], [], "o", color=pursuer_line.get_color())
    ax_traj.legend()

    ax_dist.set_xlim(0, times[-1] if times[-1] > 0 else 1.0)
    ax_dist.set_ylim(0, dists.max() * 1.05 + 1e-9)
    ax_dist.axhline(config.catch_radius, color="gray", linestyle="--", label="catch radius")
    ax_dist.set_title("Distance to target")
    ax_dist.set_xlabel("time")
    ax_dist.set_ylabel("distance")
    ax_dist.legend()

    dist_line, = ax_dist.plot([], [], color="tab:red")

    artists = (target_line, pursuer_line, target_dot, pursuer_dot, dist_line)

    # one frame every `frame_skip` steps, always ending on the final step
    frames = list(range(0, len(times), max(1, frame_skip)))
    if frames[-1] != len(times) - 1:
        frames.append(len(times) - 1)

    def draw_frame(k):
        target_line.set_data(target_hist[:k + 1, 0], target_hist[:k + 1, 1])
        pursuer_line.set_data(pursuer_hist[:k + 1, 0], pursuer_hist[:k + 1, 1])
        target_dot.set_data([target_hist[k, 0]], [target_hist[k, 1]])
        pursuer_dot.set_data([pursuer_hist[k, 0]], [pursuer_hist[k, 1]])
        dist_line.set_data(times[:k + 1], dists[:k + 1])
        return artists

    interval = 1000.0 / fps if fps > 0 else 20.0
    anim = FuncAnimation(fig, draw_frame, frames=frames, interval=interval,
                         blit=False, repeat=False)

    # leave the figure showing the completed run so a savefig captures it all
    draw_frame(len(times) - 1)
    fig.tight_layout()

    return result, anim


def print_stats(result: SimResult):
    np.set_printoptions(suppress=True, precision=3)
    if result.caught:
        print(f"Caught at: {result.pursuer_hist[-1]}")
        print(f"Time taken: {result.catch_time}")
    else:
        print(f"Target escaped (ran for {result.catch_time}s without capture)")


def main(argv=None):
    args = parse_args(argv)
    config = config_from_args(args)

    # keep a reference to any animation alive until plt.show() runs
    anim = None
    if args.live:
        result, anim = animate_live(config, fps=args.fps, frame_skip=args.frame_skip)
        print_stats(result)
    else:
        result = simulate(config)
        print_stats(result)
        # plot trajectories alongside the closing distance over time
        make_figure(result, config)

    if args.save:
        plt.savefig(args.save, dpi=120)
        print(f"Saved figure to {args.save}")
    if not args.no_show:
        plt.show()

    return anim


if __name__ == "__main__":
    main()
