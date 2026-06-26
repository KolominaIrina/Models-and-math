import matplotlib.pyplot as plt
import numpy as np

def F(x, lam):
    return lam * x # lam - лямбда x_(n+1) = λ⋅x_n

lam = 0.5
x0 = 0.8
n_steps = 10

x_vals = [x0] # создаём список значений х
for _ in range(n_steps): # В цикле n_steps раз вычисляем следующее значение
    x_vals.append(F(x_vals[-1], lam)) # применяем F к последнему элементу списка (x_vals[-1])

x_plot = np.linspace(0, 1, 200) # 200 равномерно распределённых точек от 0 до 1 (чтобы нарисовать гладкий график) 
plt.plot(x_plot, F(x_plot, lam), label='y = F(x)') # рисует y=λx
plt.plot(x_plot, x_plot, 'k--', label='y = x') # рисует y=x

for i in range(n_steps): # Для каждого шага i (от 0 до 9) рисуем два отрезка
    plt.plot([x_vals[i], x_vals[i]], [x_vals[i], x_vals[i+1]], 'r-', linewidth=1) # (горизонтальный) от точки (x_i, x_i) на диагонали до точки (x_i, x_{i+1}) на графике функции
    plt.plot([x_vals[i], x_vals[i+1]], [x_vals[i+1], x_vals[i+1]], 'r-', linewidth=1) # (вертикальный) от (x_i, x_{i+1}) до (x_{i+1}, x_{i+1}) на диагонали.

plt.xlabel('x_n') # подпись осей
plt.ylabel('x_{n+1}')
plt.legend() 
plt.grid() # сетка
plt.axis('equal') # одинаковый масштаб по осям
plt.show() # вывод графика
