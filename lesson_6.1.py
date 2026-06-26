import numpy as np
import matplotlib.pyplot as plt

def euler_continuous(x0, r, steps, dt=0.1):
    n_points = int(steps / dt) + 1
    x = np.zeros(n_points)
    x[0] = x0
    for i in range(n_points-1):
        x[i+1] = x[i] + dt * r * x[i] * (1 - x[i])
    indices = np.round(np.arange(0, steps+1, 1) / dt).astype(int)
    return x[indices]

np.random.seed(42)
true_r = 1.2
x0 = 0.05
steps = 30
x_true = euler_continuous(x0, true_r, steps, dt=0.05)
x_obs = x_true + np.random.normal(0, 0.02, steps+1)
x_obs = np.clip(x_obs, 0, 1)

# Перебираем r
r_values = [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
plt.figure(figsize=(10,6))
for r in r_values:
    x_model = euler_continuous(x_obs[0], r, steps)
    plt.plot(x_model, label=f'r={r}')
plt.plot(x_obs, 'o', label='Данные')
plt.xlabel('День')
plt.ylabel('Доля')
plt.legend()
plt.grid()
plt.show()