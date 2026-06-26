import numpy as np
import matplotlib.pyplot as plt

def logistic(x, lam):
    return lam * x * (1 - x)

lam = 3.5
x0 = 0.2
steps = 30

xs = [x0]
for _ in range(steps):
    xs.append(logistic(xs[-1], lam))

x_vals = np.linspace(0, 1, 200)
plt.plot(x_vals, logistic(x_vals, lam), 'b', label='F(x)')
plt.plot(x_vals, x_vals, 'k--', label='y=x')

for i in range(steps):
    plt.plot([xs[i], xs[i]], [xs[i], xs[i+1]], 'r-', lw=0.8)
    plt.plot([xs[i], xs[i+1]], [xs[i+1], xs[i+1]], 'r-', lw=0.8)

plt.xlabel('x_n'); plt.ylabel('x_{n+1}')
plt.title(f'λ = {lam}')
plt.legend(), plt.grid()
plt.axis('equal')
plt.show()