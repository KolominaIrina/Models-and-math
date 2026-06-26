import numpy as np
import matplotlib.pyplot as plt

def predict_discrete(x0, lam, steps):
    res = [x0]
    for _ in range(steps):
        res.append(lam * res[-1] * (1 - res[-1]))
    return np.array(res[1:])

# Загружаем данные 
data = np.loadtxt('lesson_6.csv', delimiter=',', skiprows=1, usecols=1)
x = data

f = x[:-1] * (1 - x[:-1])
y = x[1:]

B = 200
forecast_steps = 7
forecasts = []

print("Выполняется бутстрап...")
for i in range(B):
    idx = np.random.randint(0, len(f), len(f))
    lam = np.sum(y[idx] * f[idx]) / (np.sum(f[idx] * f[idx]) + 1e-8)
    pred = predict_discrete(x[-1], lam, forecast_steps)
    forecasts.append(pred)
    if (i+1) % 50 == 0:
        print(f"  {i+1} из {B}")

forecasts = np.array(forecasts)
mean_forecast = np.mean(forecasts, axis=0)
lower = np.percentile(forecasts, 2.5, axis=0)
upper = np.percentile(forecasts, 97.5, axis=0)

plt.figure(figsize=(10,6))
plt.plot(x, 'o-', label='Данные', markersize=4)
t_forecast = np.arange(len(x)-1, len(x)+forecast_steps) 
plt.fill_between(t_forecast[1:], lower, upper, alpha=0.3, label='95% доверительный интервал')
plt.plot(t_forecast[1:], mean_forecast, 'r-', label='Прогноз')
plt.xlabel('День')
plt.ylabel('Доля')
plt.legend()
plt.grid()
plt.show()

print("\nСредний прогноз на 7 дней:", np.round(mean_forecast, 3))
print("95% доверительный интервал:")
for i in range(forecast_steps):
    print(f"  День {i+1}: [{lower[i]:.3f}, {upper[i]:.3f}]")