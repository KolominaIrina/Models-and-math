import numpy as np
import matplotlib.pyplot as plt

def logistic(x, lam):
    return lam * x * (1 - x)

true_lam = 2.8
x0 = 0.3
steps = 30
x_true = [x0]
for i in range(steps):
    x_true.append(logistic(x_true[-1], true_lam))

noise_level = 0.02
np.random.seed(42)
x_obs = np.array(x_true) + np.random.normal(0, noise_level, steps+1)
x_obs = np.clip(x_obs, 0, 1)   

f = x_obs[:-1] * (1 - x_obs[:-1])   
y = x_obs[1:]                       
lam_est = np.sum(y * f) / np.sum(f**2)

print(f"Истинное λ = {true_lam}")
print(f"Оцененное λ = {lam_est:.4f}")

x_pred = [x_obs[0]]
for i in range(steps):
    x_pred.append(logistic(x_pred[-1], lam_est))

plt.plot(x_obs, 'o', label='Зашумленные данные')
plt.plot(x_true, '-', label='Реальная динамика')
plt.plot(x_pred, '--', label=f'Прогноз с λ≈{lam_est:.3f}')
plt.legend(); plt.show()