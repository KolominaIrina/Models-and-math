import numpy as np
import matplotlib.pyplot as plt

# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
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

def find_r_continuous(x_train):
    best_r = 0.5
    best_mse = np.inf
    for r in np.arange(0.3, 2.5, 0.05):
        x_model = euler_continuous(x_train[0], r, len(x_train)-1)
        mse = np.mean((x_model - x_train)**2)
        if mse < best_mse:
            best_mse = mse
            best_r = r
    return best_r

# БУТСТРАП ДЛЯ ДИСКРЕТНОЙ МОДЕЛИ
def bootstrap_discrete(x, forecast_days, B=200):
    """Возвращает средний прогноз, нижнюю и верхнюю границы 95% доверительного интервала"""
    f = x[:-1] * (1 - x[:-1])
    y = x[1:]
    N = len(f)
    forecasts = []
    for _ in range(B):
        idx = np.random.randint(0, N, N)
        lam = np.sum(y[idx] * f[idx]) / (np.sum(f[idx] * f[idx]) + 1e-8)
        pred = predict_discrete(x[-1], lam, forecast_days)
        forecasts.append(pred)
    forecasts = np.array(forecasts)
    mean_forecast = np.mean(forecasts, axis=0)
    lower = np.percentile(forecasts, 2.5, axis=0)
    upper = np.percentile(forecasts, 97.5, axis=0)
    return mean_forecast, lower, upper

# ПРЕДСКАЗАТЕЛЬ
def predict_epidemic(data, forecast_days=7, val_frac=0.2, bootstrap=True, B=200):
    x = np.asarray(data).flatten()
    n = len(x)
    if n < 4:
        raise ValueError("Нужно хотя бы 4 точки")

    val_size = max(1, int(n * val_frac))
    train_x = x[:-val_size]
    val_x = x[-val_size:]

    # Дискретная модель
    lam = fit_lambda_discrete(train_x)
    pred_disc = predict_discrete(train_x[-1], lam, val_size)
    rmse_disc = np.sqrt(np.mean((pred_disc[:len(val_x)] - val_x[:len(pred_disc)])**2))

    # Непрерывная модель
    r_cont = find_r_continuous(train_x)
    pred_cont = euler_continuous(train_x[-1], r_cont, val_size)[1:]
    rmse_cont = np.sqrt(np.mean((pred_cont[:len(val_x)] - val_x[:len(pred_cont)])**2))

    print(f"RMSE дискретной модели: {rmse_disc:.4f}")
    print(f"RMSE непрерывной модели: {rmse_cont:.4f}")

    # Выбор лучшей модели
    if rmse_disc <= rmse_cont:
        best_model = 'discrete'
        best_rmse = rmse_disc
        if bootstrap:
            print("Бутстрап для дискретной модели...")
            mean_forecast, lower, upper = bootstrap_discrete(x, forecast_days, B)
            forecast = mean_forecast
        else:
            lam_full = fit_lambda_discrete(x)
            forecast = predict_discrete(x[-1], lam_full, forecast_days)
    else:
        best_model = 'continuous'
        best_rmse = rmse_cont
        if bootstrap:
            print("Предупреждение: бутстрап для непрерывной модели не реализован, строим обычный прогноз.")
        r_full = find_r_continuous(x)
        forecast = euler_continuous(x[-1], r_full, forecast_days)[1:]

    # ПОСТРОЕНИЕ ГРАФИКА
    plt.figure(figsize=(10,6))
    plt.plot(x, 'o-', label='Исторические данные', markersize=4)
    
    # Создаём массив дней для прогноза (начиная со следующего дня после последней точки)
    days_forecast = np.arange(len(x), len(x) + forecast_days)
    
    if bootstrap and best_model == 'discrete':
        # Доверительный интервал только для прогнозных дней
        plt.fill_between(days_forecast, lower, upper, alpha=0.3, label='95% доверительный интервал')
        # Линия среднего прогноза
        plt.plot(days_forecast, mean_forecast, 'r-', label='Средний прогноз (бутстрап)')
        # Соединяем последнюю точку данных с началом прогноза 
        plt.plot([len(x)-1, days_forecast[0]], [x[-1], mean_forecast[0]], 'r--', linewidth=1)
    else:
        # Прогноз без бутстрапа
        days_full = np.arange(len(x)-1, len(x)+forecast_days)
        plt.plot(days_full, [x[-1]] + list(forecast), 'ro--', label=f'Прогноз ({best_model}, RMSE={best_rmse:.3f})')
    
    plt.xlabel('День')
    plt.ylabel('Доля')
    plt.legend()
    plt.grid()
    plt.show()
    
    if bootstrap and best_model == 'discrete':
        return forecast, best_model, best_rmse, (lower, upper)
    else:
        return forecast, best_model, best_rmse

if __name__ == "__main__":
    # Загружаем данные 
    data = np.loadtxt('lesson_8.csv', delimiter=',', skiprows=1, usecols=1)
    print("Загружено точек:", len(data))
    
    # Прогноз с бутстрапом (для дискретной модели)
    result = predict_epidemic(data, forecast_days=7, bootstrap=True, B=200)
    if len(result) == 4:
        pred, model, rmse, ci = result
        print(f"\nЛучшая модель: {model}, RMSE={rmse:.4f}")
        print("Средний прогноз на 7 дней:", np.round(pred, 3))
        print("95% доверительный интервал:")
        for i in range(len(ci[0])):
            print(f"  День {i+1}: [{ci[0][i]:.3f}, {ci[1][i]:.3f}]")
    else:
        pred, model, rmse = result
        print(f"Лучшая модель: {model}, RMSE={rmse:.4f}")
        print("Прогноз:", np.round(pred, 3))