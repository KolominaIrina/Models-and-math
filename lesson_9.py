import numpy as np
import matplotlib.pyplot as plt

def fit_lambda(x):
    f = x[:-1] * (1 - x[:-1])
    y = x[1:]
    lam = np.sum(y * f) / (np.sum(f*f) + 1e-8)
    return lam

def predict(x0, lam, steps):
    """Возвращает список прогнозных значений (без начального x0)"""
    res = [x0]
    for _ in range(steps):
        res.append(lam * res[-1] * (1 - res[-1]))
    return res[1:]   # только прогноз

# Лоси 
def example_elk():
    np.random.seed(42)
    true_lam = 2.2
    x0 = 0.1
    years = 20
    x_true = [x0]
    for i in range(years):
        x_true.append(true_lam * x_true[-1] * (1 - x_true[-1]))
    x_obs = np.array(x_true) + np.random.normal(0, 0.02, years+1)
    x_obs = np.clip(x_obs, 0, 1)
    lam_est = fit_lambda(x_obs)
    forecast = predict(x_obs[-1], lam_est, 5)
    plt.figure(figsize=(8,5))
    plt.plot(range(years+1), x_obs, 'o-', label='Данные (лоси)')
    plt.plot(range(years, years+6), [x_obs[-1]] + forecast, 'ro--', label='Прогноз')
    plt.xlabel('Год'); plt.ylabel('Доля'); plt.title(f'Популяция лосей, λ = {lam_est:.3f}')
    plt.legend(); plt.grid(); plt.show()

# Вирусное видео (черемшаааааа)
def example_viral():
    np.random.seed(123)
    true_lam = 2.8
    x0 = 0.02
    days = 30
    x_true = [x0]
    for i in range(days):
        x_true.append(true_lam * x_true[-1] * (1 - x_true[-1]))
    x_obs = np.array(x_true) + np.random.normal(0, 0.01, days+1)
    x_obs = np.clip(x_obs, 0, 1)
    lam_est = fit_lambda(x_obs)
    forecast = predict(x_obs[-1], lam_est, 7)
    plt.figure(figsize=(8,5))
    plt.plot(range(days+1), x_obs, 'o-', label='Просмотры')
    plt.plot(range(days, days+8), [x_obs[-1]] + forecast, 'ro--', label='Прогноз')
    plt.xlabel('День'); plt.ylabel('Доля'); plt.title(f'Вирусное видео, λ = {lam_est:.3f}')
    plt.legend(); plt.grid(); plt.show()

# Затухающие колебания
def example_decay():
    np.random.seed(7)
    true_lam = 0.8
    x0 = 0.9
    steps = 20
    x_true = [x0]
    for i in range(steps):
        x_true.append(true_lam * x_true[-1] * (1 - x_true[-1]))
    x_obs = np.array(x_true) + np.random.normal(0, 0.02, steps+1)
    x_obs = np.clip(x_obs, 0, 1)
    lam_est = fit_lambda(x_obs)
    forecast = predict(x_obs[-1], lam_est, 5)
    plt.figure(figsize=(8,5))
    plt.plot(range(steps+1), x_obs, 'o-', label='Амплитуда')
    plt.plot(range(steps, steps+6), [x_obs[-1]] + forecast, 'ro--', label='Прогноз')
    plt.xlabel('Время'); plt.ylabel('Амплитуда'); plt.title(f'Затухание, λ = {lam_est:.3f}')
    plt.legend(); plt.grid(); plt.show()

# Волны-убийцы 
def example_rogue_waves():
    lam = 3.9
    x = 0.2
    steps = 200
    wave_heights = []
    for i in range(steps):
        x = lam * x * (1 - x)
        wave_heights.append(x)
    threshold = 0.95
    rogue_events = [i for i, h in enumerate(wave_heights) if h > threshold]
    plt.figure(figsize=(12,5))
    plt.plot(wave_heights, 'b-', alpha=0.7, label='Высота волны (усл. ед.)')
    plt.scatter(rogue_events, [wave_heights[i] for i in rogue_events], 
                color='red', s=80, label='Волны-убийцы >0.95', zorder=5)
    plt.axhline(threshold, color='orange', linestyle='--', label='Порог')
    plt.xlabel('Время (шаги)')
    plt.ylabel('Высота волны')
    plt.title('Волны-убийцы')
    plt.legend()
    plt.grid()
    plt.show()
    print(f"Всего шагов: {steps}")
    print(f"Число волн-убийц: {len(rogue_events)}")
    print(f"Вероятность: {len(rogue_events)/steps*100:.1f}%")

# Запуск всех примеров 
if __name__ == "__main__":
    example_elk()
    example_viral()
    example_decay()
    example_rogue_waves()