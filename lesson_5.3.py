import numpy as np
import matplotlib.pyplot as plt

def logistic_solution(t, x0, r):
    return x0 / (x0 + (1 - x0) * np.exp(-r * t))

lam = 3.2          
x0 = 0.1
steps = 30

# Дискретная модель 
x_disc = [x0]
for i in range(steps):
    x_disc.append(lam * x_disc[-1] * (1 - x_disc[-1]))

# Непрерывная модель 
r_cont = 1.2       
t_cont = np.linspace(0, steps, 300)
x_cont = logistic_solution(t_cont, x0, r_cont)

plt.figure(figsize=(8,5))
plt.plot(x_disc, 'o-', label='Дискретная, λ=3.2')
plt.plot(t_cont, x_cont, 'r-', label='Непрерывная, r=1.2')
plt.xlabel('Время / шаги')
plt.ylabel('x')
plt.legend()
plt.grid()
plt.show()