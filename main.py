import numpy as np
import matplotlib.pyplot as plt

# settings
dt = 0.01
catch_radius = 0.05

u = 1
v = 2

# initial positions

T = np.array([0.0, 0.0])
P = np.array([30.0, 0.0])

T_hist = [T.copy()]
P_hist = [P.copy()]
times = [0.0]

# main simulation

t = 0.0

while (np.linalg.norm(T - P) > catch_radius): 
    T[1] += u*dt 
    P += v * (T - P)/np.linalg.norm(T-P) * dt 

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

