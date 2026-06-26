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

def fit_lambda_discrete(x):
    f = x[:-1] * (1 - x[:-1])
    y = x[1:]
    lam = np.sum(y * f) / (np.sum(f*f) + 1e-8)
    return lam

def predict_discrete(x0, lam, steps):
    res = [x0]
    for _ in range(steps):
        res.append(lam * res[-1] * (1 - res[-1]))
    return np.array(res[1:])

# Загрузка данных из CSV
data = np.loadtxt('lesson_6.csv', delimiter=',', skiprows=1, usecols=1)
print("Файл загружен, количество точек:", len(data))

x_obs = data
steps = len(x_obs) - 1   # последняя точка - последний известный день

r_manual = 1.2    # Подобранное число

lam_est = fit_lambda_discrete(x_obs)
print(f"Оценённое λ для дискретной модели: {lam_est:.3f}")

# Прогноз на 7 дней
forecast_steps = 7

# Непрерывная модель (с ручным r)
cont_forecast = euler_continuous(x_obs[-1], r_manual, forecast_steps)[1:]  # убираем начальную точку

# Дискретная модель (с λ по МНК)
disc_forecast = predict_discrete(x_obs[-1], lam_est, forecast_steps)

plt.figure(figsize=(8,5))

# Исходные данные
plt.plot(x_obs, 'o', label='Исторические данные', markersize=4)

# Прогноз непрерывной модели
plt.plot(range(len(x_obs)-1, len(x_obs)+forecast_steps),
         [x_obs[-1]] + list(cont_forecast),
         'r--o', label=f'Непрерывная модель, r={r_manual}')

# Прогноз дискретной модели
plt.plot(range(len(x_obs)-1, len(x_obs)+forecast_steps),
         [x_obs[-1]] + list(disc_forecast),
         'g--o', label=f'Дискретная модель, λ={lam_est:.2f}')

plt.xlabel('День')
plt.ylabel('Доля заболевших')
plt.title('Сравнение прогнозов на 7 дней')
plt.legend()
plt.grid()
plt.show()
