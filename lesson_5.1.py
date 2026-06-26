import numpy as np
import matplotlib.pyplot as plt

def logistic_solution(t, x0, r):
    # Аналитическое решение логистического уравнения
    return x0 / (x0 + (1 - x0) * np.exp(-r * t))

# Параметры
x0 = 0.1
r_vals = [0.5, 1.0, 2.0]
t = np.linspace(0, 20, 200)

plt.figure(figsize=(8,5))
for r in r_vals:
    x = logistic_solution(t, x0, r)
    plt.plot(t, x, label=f'r = {r}')
plt.xlabel('t')
plt.ylabel('x(t)')
plt.title('Логистическая кривая (аналитическое решение)')
plt.legend()
plt.grid()
plt.show()