import numpy as np
import matplotlib.pyplot as plt

# settings
dt = 0.01
catch_radius = 0.05

u = 1
v = 2

# strength of the target's random wandering (diffusion coefficient)
brownian_scale = 0.6
seed = 0
rng = np.random.default_rng(seed)

# target drifts along +y but wanders via Brownian motion (see loop below)
T_vel = np.array([0.0, u])

# initial positions

T = np.array([0.0, 0.0])
P = np.array([30.0, 0.0])

T_hist = [T.copy()]
P_hist = [P.copy()]
times = [0.0]

# main simulation

t = 0.0

while (np.linalg.norm(T - P) > catch_radius):
    # target = upward drift + Brownian random walk. the sqrt(dt) factor is
    # the proper Wiener increment so the wandering is resolution-independent.
    T += T_vel * dt + brownian_scale * np.sqrt(dt) * rng.standard_normal(2)

    # aim at where the target will be, not where it is now (lead pursuit).
    # estimate time-to-intercept as range / pursuer speed, so the lead
    # shrinks to zero as the pursuer closes in and capture stays guaranteed.
    range_to_target = np.linalg.norm(T - P)
    aim = T + T_vel * (range_to_target / v)
    P += v * (aim - P)/np.linalg.norm(aim - P) * dt

    T_hist.append(T.copy())
    P_hist.append(P.copy())

    t += dt

np.set_printoptions(suppress=True, precision=3)

print(f"Caught at: {P}")
print(f"Time taken: {t}")

# plot 

T_hist = np.array(T_hist)
P_hist = np.array(P_hist)

plt.plot(T_hist[ : , 0], T_hist[ : , 1], label="Target")
plt.plot(P_hist[ : , 0], P_hist[ : , 1], label="Pursuer")
plt.axis("equal")
plt.legend()
plt.show()

