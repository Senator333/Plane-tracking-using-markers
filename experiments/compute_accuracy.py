import numpy as np
import cv2
import sys
import os
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.camera import K, DIST, W, H, FX, FY, CX, CY, euler_to_rotation_matrix
from src.markers import object_points

NOISE_STD = 0.5          # Стандартное отклонение шума (пиксели)

GRID_X_MIN = -300.0      # Минимальный X на плоскости (мм)
GRID_X_MAX = 300.0       # Максимальный X на плоскости (мм)
GRID_Y_MIN = -300.0      # Минимальный Y на плоскости (мм)
GRID_Y_MAX = 300.0       # Максимальный Y на плоскости (мм)
GRID_STEP = 10.0         # Шаг сетки (мм)

NUM_TRIALS = 150         # Количество испытаний на точку
RANDOM_SEED = 42         # Фиксированный seed для воспроизводимости

def inverse_project_point(u, v, R, tvec, fx, fy, cx, cy, W, H):
    # Проверяем, что точка в кадре
    if u < 0 or u >= W or v < 0 or v >= H:
        return None
    
    # Строим линейную систему A * [X, Y]^T = b
    A = np.array([
        [(u - cx) * R[2, 0] - fx * R[0, 0], (u - cx) * R[2, 1] - fx * R[0, 1]],
        [(v - cy) * R[2, 0] - fy * R[1, 0], (v - cy) * R[2, 1] - fy * R[1, 1]]
    ])
    
    b = np.array([
        fx * tvec[0] - (u - cx) * tvec[2],
        fy * tvec[1] - (v - cy) * tvec[2]
    ])
    
    try:
        XY = np.linalg.solve(A, b)
        return XY
    except np.linalg.LinAlgError:
        return None


def compute_accuracy_for_point(point_3d, object_points, num_trials, noise_std,
                                K_mat, DIST, W, H, FX, FY, CX, CY):

    errors = []
    
    for _ in range(num_trials):
        # 1. Генерируем случайную позу
        roll = np.random.uniform(-1, 1)
        pitch = np.random.uniform(-1, 1)
        yaw = np.random.uniform(-1, 1)
        tx = np.random.uniform(-30, 30)
        ty = np.random.uniform(-30, 30)
        tz = np.random.uniform(1100, 1101)
        
        R_true = euler_to_rotation_matrix(roll, pitch, yaw)
        tvec_true = np.array([[tx], [ty], [tz]], dtype=np.float64)
        rvec_true, _ = cv2.Rodrigues(R_true)
        
        # 2. Проецируем метки в 2D через истинную позу
        markers_2d, _ = cv2.projectPoints(object_points, rvec_true, tvec_true, K_mat, DIST)
        markers_2d = markers_2d.reshape(-1, 2)
        
        # Проверяем, что все метки в кадре
        if not np.all((markers_2d[:, 0] >= 0) & (markers_2d[:, 0] < W) &
                      (markers_2d[:, 1] >= 0) & (markers_2d[:, 1] < H)):
            continue
        
        # 3. Добавляем шум только к меткам
        noise = np.random.normal(0, noise_std, markers_2d.shape)
        markers_2d_noisy = markers_2d + noise
        
        # 4. Проецируем точку в 2D через истинную позу БЕЗ шума
        point_3d_full = np.array([[point_3d[0], point_3d[1], 0.0]], dtype=np.float64)
        point_2d, _ = cv2.projectPoints(point_3d_full, rvec_true, tvec_true, K_mat, DIST)
        point_2d = point_2d.reshape(-1, 2)[0]
        
        # 5. Восстанавливаем позу через solvePnP по зашумлённым меткам
        ret, rvec_est, tvec_est = cv2.solvePnP(object_points, markers_2d_noisy, K_mat, DIST)
        if not ret:
            continue
        
        R_est, _ = cv2.Rodrigues(rvec_est)
        
        # 6. Через восстановленную позу проецируем точку обратно в 3D
        point_est = inverse_project_point(point_2d[0], point_2d[1], R_est, tvec_est.flatten(),
                                          FX, FY, CX, CY, W, H)
        
        if point_est is None:
            continue
        
        # 7. Считаем ошибку
        error = np.linalg.norm(np.array(point_3d) - point_est)
        errors.append(error)
    
    if len(errors) == 0:
        return np.nan
    
    return np.mean(errors)


def compute_accuracy_map():
    print("Вычисление карты точности...")
    print(f"Сетка: X=[{GRID_X_MIN}, {GRID_X_MAX}], Y=[{GRID_Y_MIN}, {GRID_Y_MAX}], шаг={GRID_STEP} мм")
    print(f"Испытаний на точку: {NUM_TRIALS}")

    # Создаём сетку точек
    x_coords = np.arange(GRID_X_MIN, GRID_X_MAX + GRID_STEP, GRID_STEP)
    y_coords = np.arange(GRID_Y_MIN, GRID_Y_MAX + GRID_STEP, GRID_STEP)
    
    X, Y = np.meshgrid(x_coords, y_coords)
    accuracy_map = np.zeros_like(X)
    
    start_time = time.time()
    
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            point = (X[i, j], Y[i, j])
            accuracy = compute_accuracy_for_point(
                point, object_points, NUM_TRIALS, NOISE_STD,
                K, DIST, W, H, FX, FY, CX, CY
            )
            accuracy_map[i, j] = accuracy
    
    elapsed = time.time() - start_time
    print(f"Вычисление завершено за {elapsed:.1f} секунд")
    
    # Сохраняем результаты в CSV
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(PROJECT_ROOT, 'results'), exist_ok=True)
    csv_path = os.path.join(PROJECT_ROOT, 'results', 'accuracy_map.csv')
    with open(csv_path, 'w') as f:
        f.write('X,Y,accuracy\n')
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                f.write(f'{X[i,j]},{Y[i,j]},{accuracy_map[i,j]}\n')
    print(f"Результаты сохранены: {csv_path}")
    
    return X, Y, accuracy_map

if __name__ == '__main__':
    # Фиксируем seed для воспроизводимости
    np.random.seed(RANDOM_SEED)
    
    # Вычисляем карту точности
    X, Y, accuracy_map = compute_accuracy_map()
    
    # Статистика
    valid_mask = ~np.isnan(accuracy_map)
    if np.any(valid_mask):
        print(f"\nСтатистика точности:")
        print(f"  Минимальная ошибка: {np.nanmin(accuracy_map):.3f} мм")
        print(f"  Максимальная ошибка: {np.nanmax(accuracy_map):.3f} мм")
        print(f"  Средняя ошибка: {np.nanmean(accuracy_map):.3f} мм")
        print(f"  Медианная ошибка: {np.nanmedian(accuracy_map):.3f} мм")