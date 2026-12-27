import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tool.config_loader import load_config


# ============================================================================
# ПАРАМЕТРЫ ВИЗУАЛИЗАЦИИ
# ============================================================================

# Уровни точности для концентрических кругов (мм)
CONTOUR_LEVELS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0]

# Цветовая карта (красный = плохо, зелёный = хорошо)
COLOR_MAP = 'RdYlGn_r'


# ============================================================================
# ФУНКЦИЯ ЗАГРУЗКИ КАРТЫ ТОЧНОСТИ
# ============================================================================

def load_accuracy_map(csv_path):
    """
    Загружает карту точности из CSV.
    
    CSV формат: X,Y,accuracy (по одной строке на точку сетки)
    
    Returns:
        X, Y: матрицы координат (meshgrid)
        accuracy_map: матрица ошибок
    """
    # Загружаем CSV, пропускаем заголовок
    data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
    
    # Определяем размер сетки по количеству уникальных X и Y
    x_unique = np.unique(data[:, 0])
    y_unique = np.unique(data[:, 1])
    nx = len(x_unique)
    ny = len(y_unique)
    
    # Преобразуем плоский список в матрицы (сетки)
    X = data[:, 0].reshape(ny, nx)
    Y = data[:, 1].reshape(ny, nx)
    accuracy = data[:, 2].reshape(ny, nx)
    
    return X, Y, accuracy

# ============================================================================
# ФУНКЦИЯ ОТРИСОВКИ МИШЕНИ
# ============================================================================

def plot_accuracy_map(X, Y, accuracy_map, config, filename=None):
    """
    Визуализирует карту точности в виде мишени.
    
    Args:
        X, Y: матрицы координат (meshgrid)
        accuracy_map: матрица ошибок
        config: словарь с конфигурацией (для меток и размера плоскости)
        filename: путь для сохранения (если None, показывает на экране)
    """
    print("Построение визуализации...")
    
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Маскируем NaN значения
    accuracy_map_masked = np.ma.masked_invalid(accuracy_map)
    
    # Определяем диапазон для цветовой карты
    vmin = min(CONTOUR_LEVELS)
    vmax = max(CONTOUR_LEVELS)
    
    # 1. Рисуем тепловую карту (heatmap)
    im = ax.pcolormesh(X, Y, accuracy_map_masked, cmap=COLOR_MAP, vmin=vmin, vmax=vmax,
                       shading='auto', alpha=0.8)
    
    # 2. Рисуем концентрические круги (изолинии точности)
    contours = ax.contour(X, Y, accuracy_map_masked, levels=CONTOUR_LEVELS,
                          colors='black', linewidths=1.5, alpha=0.7)
    ax.clabel(contours, inline=True, fontsize=9, fmt='%.1f мм')
    
    # 3. Рисуем метки из конфигурации
    marker_positions = config['marker_positions']
    for i, (x, y) in enumerate(marker_positions):
        ax.plot(x, y, 'o', color='blue', markersize=12, markeredgecolor='black',
                markeredgewidth=2, zorder=5)
        ax.text(x + 15, y - 15, f'#{i}', fontsize=10, color='blue', fontweight='bold')
    
    # 4. Рисуем границы плоскости из конфигурации
    plane_width = config['plane_width']
    plane_height = config['plane_height']
    half_w = plane_width / 2
    half_h = plane_height / 2
    
    plane_rect = plt.Rectangle((-half_w, -half_h), plane_width, plane_height, fill=False,
                               edgecolor='red', linewidth=2, linestyle='--',
                               label=f'Плоскость {plane_width:.0f}×{plane_height:.0f} мм')
    ax.add_patch(plane_rect)
    
    # Настройки осей
    ax.set_xlabel('X, мм', fontsize=12)
    ax.set_ylabel('Y, мм', fontsize=12)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)
    
    # Заголовок
    title = 'Карта точности определения координат'
    ax.set_title(title, fontsize=13, fontweight='bold')
    
    # Цветовая шкала
    cbar = plt.colorbar(im, ax=ax, label='Точность, мм')
    cbar.set_ticks(CONTOUR_LEVELS)
    
    plt.tight_layout()
    
    # Сохраняем или показываем
    if filename:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Визуализация сохранена: {filename}")
    else:
        plt.show()

# ============================================================================
# ОСНОВНОЙ БЛОК
# ============================================================================

if __name__ == '__main__':
    # Пути
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(PROJECT_ROOT, 'tool', 'config.json')
    csv_path = os.path.join(PROJECT_ROOT, 'results', 'tool', 'accuracy_map.csv')
    output_path = os.path.join(PROJECT_ROOT, 'results', 'tool', 'accuracy_map.png')
    
    # Проверяем, что CSV существует
    if not os.path.exists(csv_path):
        print(f"Ошибка: файл {csv_path} не найден.")
        print("Сначала запустите: python tool/run_simulation.py")
        sys.exit(1)
    
    # Загружаем конфигурацию
    print("Загрузка конфигурации...")
    config = load_config(config_path)
    
    # Загружаем карту точности
    print("Загрузка карты точности...")
    X, Y, accuracy_map = load_accuracy_map(csv_path)
    
    print(f"Сетка: {X.shape[1]}×{X.shape[0]} точек")
    print(f"Диапазон X: [{X.min():.0f}, {X.max():.0f}] мм")
    print(f"Диапазон Y: [{Y.min():.0f}, {Y.max():.0f}] мм")
    print(f"Диапазон точности: [{np.nanmin(accuracy_map):.3f}, {np.nanmax(accuracy_map):.3f}] мм")
    
    # Визуализируем
    plot_accuracy_map(X, Y, accuracy_map, config, filename=output_path)