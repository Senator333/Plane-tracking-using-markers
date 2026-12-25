import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tool.config_loader import load_config, print_config


def project_to_2d(points_3d, fx, fy, cx, cy, tz):
    """
    Проецирует 3D точки (X, Y, 0) в 2D пиксели (u, v).
    
    Args:
        points_3d: массив (N, 2) с координатами (X, Y) в мм
        fx, fy: фокусное расстояние в пикселях
        cx, cy: центр кадра в пикселях
        tz: расстояние до камеры в мм
    
    Returns:
        Массив (N, 2) с координатами (u, v) в пикселях
    """
    # Формула перспективной проекции: u = fx * (X / tz) + cx
    u = fx * points_3d[:, 0] / tz + cx
    v = fy * points_3d[:, 1] / tz + cy
    return np.column_stack([u, v])


def visualize_camera_view(config, filename=None):
    """
    Визуализирует вид камеры: плоскость с метками в пиксельных координатах.
    """
    # Получаем параметры
    cam = config['camera']
    fx, fy = cam['fx'], cam['fy']
    cx, cy = cam['cx'], cam['cy']
    tz = config['vibration']['tz_mean']
    width, height = int(cam['width']), int(cam['height'])
    
    plane_width = config['plane_width']
    plane_height = config['plane_height']
    marker_positions = config['marker_positions']
    
    # Создаём фигуру с размером кадра
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Рисуем границы кадра камеры
    frame = plt.Rectangle((0, 0), width, height, fill=False,
                          edgecolor='black', linewidth=3)
    ax.add_patch(frame)
    
    # Рисуем оптический центр
    ax.plot(cx, cy, 'r+', markersize=20, markeredgewidth=3, label='Оптический центр')
    
    # Проецируем углы плоскости
    half_w = plane_width / 2
    half_h = plane_height / 2
    plane_corners = np.array([
        [-half_w, -half_h],
        [ half_w, -half_h],
        [ half_w,  half_h],
        [-half_w,  half_h]
    ])
    plane_corners_2d = project_to_2d(plane_corners, fx, fy, cx, cy, tz)
    
    # Рисуем проекцию плоскости
    plane_polygon = plt.Polygon(plane_corners_2d, fill=True, 
                                facecolor='lightblue', edgecolor='blue',
                                linewidth=2, alpha=0.3, label='Плоскость')
    ax.add_patch(plane_polygon)
    
    # Проецируем и рисуем метки
    markers_2d = project_to_2d(marker_positions, fx, fy, cx, cy, tz)
    for i, (u, v) in enumerate(markers_2d):
        ax.plot(u, v, 'o', color='red', markersize=15, 
                markeredgecolor='black', markeredgewidth=2, zorder=5)
        ax.text(u + 20, v - 20, f'#{i}\n({u:.0f}, {v:.0f}) px', 
                fontsize=9, color='red', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    # Настройки
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)  # Инвертируем Y (в изображениях Y идёт вниз)
    ax.set_xlabel('U, пиксели', fontsize=12)
    ax.set_ylabel('V, пиксели', fontsize=12)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    title = f'Вид камеры: плоскость {plane_width:.0f}×{plane_height:.0f} мм на расстоянии {tz:.0f} мм'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Информация о конфигурации
    info_text = (
        f"Камера: {width}×{height} px\n"
        f"FX={fx:.0f}, FY={fy:.0f} px\n"
        f"Центр: ({cx:.0f}, {cy:.0f}) px\n"
        f"Расстояние: {tz:.0f} мм (из vibration.tz_mean)"
    )
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
    
    ax.legend(loc='lower right', fontsize=10)
    
    plt.tight_layout()
    
    if filename:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Визуализация сохранена: {filename}")
    else:
        plt.show()


if __name__ == '__main__':
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(PROJECT_ROOT, 'tool', 'config.json')
    
    print("Загрузка конфигурации...")
    config = load_config(config_path)
    print_config(config)
    
    print("\nПостроение визуализации камеры...")
    output_path = os.path.join(PROJECT_ROOT, 'results', 'renders', 'camera_view.png')
    visualize_camera_view(config, filename=output_path)