import numpy as np
import cv2
import sys
import os
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tool.config_loader import load_config, print_config
from src.camera import euler_to_rotation_matrix
from tool.simulation.accuracy import inverse_project_point, compute_accuracy_for_point

# ============================================================================
# ФУНКЦИЯ ВЫЧИСЛЕНИЯ КАРТЫ ТОЧНОСТИ
# ============================================================================

def compute_accuracy_map(config):
    """Вычисляет карту точности для всей сетки точек."""
    print("Вычисление карты точности...")
    
    # Извлекаем параметры из конфигурации
    cam = config['camera']
    vibration = config['vibration']
    noise_std = config['noise_std']
    sim = config['simulation']
    marker_positions = config['marker_positions']
    
    FX, FY = cam['fx'], cam['fy']
    CX, CY = cam['cx'], cam['cy']
    DIST = cam['dist']
    W, H = int(cam['width']), int(cam['height'])
    
    grid_size = sim['grid_size']
    grid_step = sim['grid_step']
    num_trials = sim['num_trials']
    
    print(f"Сетка: {grid_size[0]}×{grid_size[1]} мм, шаг={grid_step} мм")
    print(f"Испытаний на точку: {num_trials}")
    print(f"Камера: FX={FX}, FY={FY}, разрешение {W}×{H}")
    print(f"Расстояние: {vibration['tz_mean']}±{vibration['tz_std']} мм")
    print(f"Шум меток: {noise_std} px")
    
    # Создаём матрицу камеры
    K_mat = np.array([[FX, 0, CX],
                      [0, FY, CY],
                      [0, 0, 1]], dtype=np.float64)
    
    # Создаём 3D координаты меток (добавляем Z=0)
    object_points = np.column_stack([marker_positions, np.zeros(len(marker_positions))])
    
    # Создаём сетку точек
    grid_half_x = grid_size[0] / 2
    grid_half_y = grid_size[1] / 2
    x_coords = np.arange(-grid_half_x, grid_half_x + grid_step, grid_step)
    y_coords = np.arange(-grid_half_y, grid_half_y + grid_step, grid_step)
    
    X, Y = np.meshgrid(x_coords, y_coords)
    accuracy_map = np.zeros_like(X)
    
    start_time = time.time()
    total_points = X.size
    processed = 0
    
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            point = (X[i, j], Y[i, j])
            accuracy = compute_accuracy_for_point(
                point, object_points, num_trials, noise_std,
                vibration, K_mat, DIST, W, H, FX, FY, CX, CY
            )
            accuracy_map[i, j] = accuracy
            processed += 1
            
            if processed % 100 == 0:
                elapsed = time.time() - start_time
                progress = processed / total_points * 100
                eta = elapsed / processed * (total_points - processed)
                print(f"  Прогресс: {progress:.1f}% ({processed}/{total_points}), "
                      f"осталось: {eta:.0f} сек")
    
    elapsed = time.time() - start_time
    print(f"Вычисление завершено за {elapsed:.1f} секунд")
    
    # Сохраняем результаты в CSV
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(PROJECT_ROOT, 'results', 'tool'), exist_ok=True)
    csv_path = os.path.join(PROJECT_ROOT, 'results', 'tool', 'accuracy_map.csv')
    with open(csv_path, 'w') as f:
        f.write('X,Y,accuracy\n')
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                f.write(f'{X[i,j]},{Y[i,j]},{accuracy_map[i,j]}\n')
    print(f"Результаты сохранены: {csv_path}")
    
    return X, Y, accuracy_map


# ============================================================================
# ОСНОВНОЙ БЛОК
# ============================================================================

if __name__ == '__main__':
    # Загружаем конфигурацию
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(PROJECT_ROOT, 'tool', 'config.json')
    
    print("Загрузка конфигурации...")
    config = load_config(config_path)
    print_config(config)
    
    # Фиксируем seed для воспроизводимости
    np.random.seed(config['simulation']['seed'])
    
    # Вычисляем карту точности
    X, Y, accuracy_map = compute_accuracy_map(config)
    
    # Статистика
    valid_mask = ~np.isnan(accuracy_map)
    if np.any(valid_mask):
        print(f"\nСтатистика точности:")
        print(f"  Минимальная ошибка: {np.nanmin(accuracy_map):.3f} мм")
        print(f"  Максимальная ошибка: {np.nanmax(accuracy_map):.3f} мм")
        print(f"  Средняя ошибка: {np.nanmean(accuracy_map):.3f} мм")
        print(f"  Медианная ошибка: {np.nanmedian(accuracy_map):.3f} мм")