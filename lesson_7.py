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

# ФУНКЦИЯ-ПРЕДСКАЗАТЕЛЬ
def predict_epidemic(data, forecast_days=7, val_frac=0.2):
    x = np.asarray(data).flatten()
    n = len(x)
    if n < 4:
        raise ValueError("Нужно хотя бы 4 точки данных")

    val_size = max(1, int(n * val_frac))
    train_x = x[:-val_size]
    val_x = x[-val_size:]

    lam = fit_lambda_discrete(train_x)
    pred_disc = predict_discrete(train_x[-1], lam, val_size)
    rmse_disc = np.sqrt(np.mean((pred_disc[:len(val_x)] - val_x[:len(pred_disc)])**2))

    r_cont = find_r_continuous(train_x)
    pred_cont = euler_continuous(train_x[-1], r_cont, val_size)[1:]
    rmse_cont = np.sqrt(np.mean((pred_cont[:len(val_x)] - val_x[:len(pred_cont)])**2))

    if rmse_disc <= rmse_cont:
        best_model = 'discrete'
        best_rmse = rmse_disc
        lam_full = fit_lambda_discrete(x)
        forecast = predict_discrete(x[-1], lam_full, forecast_days)
    else:
        best_model = 'continuous'
        best_rmse = rmse_cont
        r_full = find_r_continuous(x)
        forecast = euler_continuous(x[-1], r_full, forecast_days)[1:]

    # График
    plt.figure(figsize=(10,6))
    plt.plot(x, 'o-', label='Исторические данные', markersize=4)
    plt.plot(range(len(x)-1, len(x)+forecast_days),
             [x[-1]] + list(forecast),
             'ro--', label=f'Прогноз ({best_model}, RMSE={best_rmse:.4f})')
    plt.xlabel('День')
    plt.ylabel('Доля')
    plt.legend()
    plt.grid()
    plt.show()
    return forecast, best_model, best_rmse

# ЗАГРУЗКА ДАННЫХ И ЗАПУСК
if __name__ == "__main__":
    # УКАЖИТЕ ИМЯ ВАШЕГО CSV-ФАЙЛА
    filename = 'lesson_6.csv'

    try:
        # Предполагается, что в файле два столбца: день, доля (первая строка с заголовками)
        data = np.loadtxt(filename, delimiter=',', skiprows=1, usecols=1)
        print(f"Файл {filename} загружен, точек: {len(data)}")
    except Exception as e:
        print(f"Ошибка загрузки {filename}: {e}")
        exit()

    forecast, model, rmse = predict_epidemic(data, forecast_days=7, val_frac=0.2)
    print(f"\nЛучшая модель: {model}")
    print(f"Среднеквадратичная ошибка: {rmse:.4f}")
    print("Прогноз на следующие дни:", np.round(forecast, 3))