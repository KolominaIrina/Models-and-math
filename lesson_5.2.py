import numpy as np
import matplotlib.pyplot as plt

def logistic_ode(x, r):
    return r * x * (1 - x)

def logistic_solution(t, x0, r):
    return x0 / (x0 + (1 - x0) * np.exp(-r * t))

def euler_method(f, x0, r, T, dt):
    n_steps = int(T / dt)
    t = np.linspace(0, T, n_steps + 1)
    x = np.zeros(n_steps + 1)
    x[0] = x0
    for i in range(n_steps):
        x[i+1] = x[i] + dt * f(x[i], r)
    return t, x

r = 1.0
x0 = 0.1
T = 20
dt = 0.1   

t_euler, x_euler = euler_method(logistic_ode, x0, r, T, dt)
t_analytic = np.linspace(0, T, 200)
x_analytic = logistic_solution(t_analytic, x0, r)

plt.figure(figsize=(8,5))
plt.plot(t_euler, x_euler, 'o-', label=f'Эйлер, dt={dt}')
plt.plot(t_analytic, x_analytic, 'r-', label='Аналитическое')
plt.xlabel('t')
plt.ylabel('x')
plt.legend()
plt.grid()
plt.show()