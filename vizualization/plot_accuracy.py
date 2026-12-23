import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.markers import LAYOUT


# ============================================================================
# ПАРАМЕТРЫ ВИЗУАЛИЗАЦИИ
# ============================================================================

CONTOUR_LEVELS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0]  # Уровни точности (мм)
COLOR_MAP = 'RdYlGn_r'   # Цветовая карта (красный=плохо, зелёный=хорошо)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CSV_PATH = os.path.join(PROJECT_ROOT, 'results', 'accuracy_map.csv')
OUTPUT_PATH = os.path.join(PROJECT_ROOT, 'results', 'renders', 'accuracy_map.png')

# ============================================================================
# ФУНКЦИИ
# ============================================================================

def load_accuracy_map(csv_path):
    """Загружает карту точности из CSV."""
    data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
    X = data[:, 0].reshape(-1, int(np.sqrt(len(data))))
    Y = data[:, 1].reshape(-1, int(np.sqrt(len(data))))
    accuracy = data[:, 2].reshape(-1, int(np.sqrt(len(data))))
    return X, Y, accuracy


def plot_accuracy_map(X, Y, accuracy_map, filename=OUTPUT_PATH):
    """Визуализирует карту точности в виде мишени."""
    print(f"Построение визуализации...")
    
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Маскируем NaN значения
    accuracy_map_masked = np.ma.masked_invalid(accuracy_map)
    
    # Определяем диапазон для цветовой карты
    vmin = min(CONTOUR_LEVELS)
    vmax = max(CONTOUR_LEVELS)
    
    # Рисуем heatmap
    im = ax.pcolormesh(X, Y, accuracy_map_masked, cmap=COLOR_MAP, vmin=vmin, vmax=vmax,
                       shading='auto', alpha=0.8)
    
    # Рисуем концентрические круги (изолинии точности)
    contours = ax.contour(X, Y, accuracy_map_masked, levels=CONTOUR_LEVELS,
                          colors='black', linewidths=1.5, alpha=0.7)
    ax.clabel(contours, inline=True, fontsize=9, fmt='%.1f мм')
    
    # Рисуем метки
    for i, (x, y) in enumerate(LAYOUT.values()):
        ax.plot(x, y, 'o', color='blue', markersize=12, markeredgecolor='black',
                markeredgewidth=2, zorder=5)
        ax.text(x + 15, y - 15, f'#{i}', fontsize=10, color='blue', fontweight='bold')
    
    # Рисуем границы конвейера (500×500 мм)
    conveyor = plt.Rectangle((-250, -250), 500, 500, fill=False,
                             edgecolor='red', linewidth=2, linestyle='--',
                             label='Конвейер 500×500 мм')
    ax.add_patch(conveyor)
    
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
    
    # Сохраняем
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Визуализация сохранена: {filename}")
    
    plt.show()


# ============================================================================
# ОСНОВНОЙ БЛОК
# ============================================================================

if __name__ == '__main__':
    # Загружаем карту точности
    X, Y, accuracy_map = load_accuracy_map(CSV_PATH)
    
    # Визуализируем
    plot_accuracy_map(X, Y, accuracy_map)