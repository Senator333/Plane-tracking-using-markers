import numpy as np
import cv2
import sys
import os
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tool.config_loader import load_config, print_config
from src.camera import euler_to_rotation_matrix


# ============================================================================
# ФУНКЦИЯ ОБРАТНОЙ ПРОЕКЦИИ
# ============================================================================

def inverse_project_point(u, v, R, tvec, fx, fy, cx, cy, W, H):
    """
    Обратная проекция: из 2D точки (u, v) в 3D точку (X, Y, 0) на плоскости.
    
    Решает систему уравнений:
    u = fx * (r11*X + r12*Y + tx) / (r31*X + r32*Y + tz) + cx
    v = fy * (r21*X + r22*Y + ty) / (r31*X + r32*Y + tz) + cy
    
    Возвращает (X, Y) или None, если точка за кадром.
    """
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


# ============================================================================
# ФУНКЦИЯ ВЫЧИСЛЕНИЯ ТОЧНОСТИ ДЛЯ ОДНОЙ ТОЧКИ
# ============================================================================

def compute_accuracy_for_point(point_3d, object_points, num_trials, noise_std,
                                vibration, K_mat, DIST, W, H, FX, FY, CX, CY):
    """
    Вычисляет среднюю ошибку определения координат точки через Monte-Carlo.
    
    Args:
        point_3d: (X, Y) координаты точки на плоскости (мм)
        object_points: 3D координаты меток (N, 3)
        num_trials: количество испытаний
        noise_std: стандартное отклонение шума детекции (пиксели)
        vibration: словарь с параметрами вибрации
        K_mat: матрица камеры (3x3)
        DIST: коэффициенты дисторсии
        W, H: размер кадра (пиксели)
        FX, FY, CX, CY: параметры камеры
    
    Returns:
        Средняя ошибка в мм, или np.nan если точка не видна
    """
    errors = []
    
    # Извлекаем диапазоны вибраций
    roll_range = vibration['roll_range']
    pitch_range = vibration['pitch_range']
    yaw_range = vibration['yaw_range']
    tx_range = vibration['tx_range']
    ty_range = vibration['ty_range']
    tz_mean = vibration['tz_mean']
    tz_std = vibration['tz_std']
    
    for _ in range(num_trials):
        # 1. Генерируем случайную позу
        roll = np.random.uniform(*roll_range)
        pitch = np.random.uniform(*pitch_range)
        yaw = np.random.uniform(*yaw_range)
        tx = np.random.uniform(*tx_range)
        ty = np.random.uniform(*ty_range)
        tz = np.random.normal(tz_mean, tz_std)
        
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