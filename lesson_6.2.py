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

# Те же данные, что в визуальном подборе
np.random.seed(42)
true_r = 1.2
x0 = 0.05
steps = 30
x_true = euler_continuous(x0, true_r, steps, dt=0.05)
x_obs = x_true + np.random.normal(0, 0.02, steps+1)
x_obs = np.clip(x_obs, 0, 1)

# Приближённая формула через начальный рост
# Используем первые дни, пока x < 0.1
max_frac = 0.1
ratios = []
for i in range(len(x_obs)-1):
    if x_obs[i] < max_frac and x_obs[i] > 0:
        ratios.append(np.log(x_obs[i+1] / (x_obs[i] + 1e-8)))
if len(ratios) > 0:
    r_approx = np.mean(ratios)
else:
    r_approx = 0.0

print(f"Приближённое значение r по начальному росту: {r_approx:.3f}")
print(f"Истинное r = {true_r}")

# Визуализируем модель с приближённым r
x_approx = euler_continuous(x_obs[0], r_approx, steps)
plt.figure(figsize=(8,5))
plt.plot(x_obs, 'o', label='Данные')
plt.plot(x_approx, 'r--', label=f'r≈{r_approx:.2f}')
plt.xlabel('День')
plt.ylabel('Доля')
plt.legend()
plt.grid()
plt.show()