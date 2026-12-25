import matplotlib.pyplot as plt
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tool.config_loader import load_config, print_config


def visualize_config(config, filename=None):
    """
    Визуализирует плоскость и положение меток.
    
    Args:
        config: словарь с параметрами конфигурации
        filename: путь для сохранения изображения (если None, показывает на экране)
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Получаем параметры
    plane_width = config['plane_width']
    plane_height = config['plane_height']
    marker_positions = config['marker_positions']
    
    # Рисуем плоскость (прямоугольник)
    half_w = plane_width / 2
    half_h = plane_height / 2
    
    plane = plt.Rectangle(
        (-half_w, -half_h), plane_width, plane_height,
        fill=True, facecolor='lightgray', edgecolor='black',
        linewidth=2, alpha=0.5
    )
    ax.add_patch(plane)
    
    # Рисуем оси координат
    ax.axhline(y=0, color='gray', linewidth=1, linestyle='--', alpha=0.5)
    ax.axvline(x=0, color='gray', linewidth=1, linestyle='--', alpha=0.5)
    
    # Рисуем метки
    for i, (x, y) in enumerate(marker_positions):
        # Рисуем метку как круг
        ax.plot(x, y, 'o', color='blue', markersize=15, 
                markeredgecolor='black', markeredgewidth=2, zorder=5)
        
        # Подпись метки
        ax.text(x + 15, y - 15, f'#{i}\n({x:.0f}, {y:.0f})', 
                fontsize=10, color='blue', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Настройки осей
    ax.set_xlabel('X, мм', fontsize=12)
    ax.set_ylabel('Y, мм', fontsize=12)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    # Заголовок
    title = f'Плоскость {plane_width:.0f}×{plane_height:.0f} мм с {len(marker_positions)} метками'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Легенда
    ax.legend(['Плоскость', 'Оси координат', 'Метки'], loc='upper right', fontsize=10)
    
    # Добавляем информацию о конфигурации в угол
    info_text = (
        f"Размер: {plane_width:.0f}×{plane_height:.0f} мм\n"
        f"Меток: {len(marker_positions)}\n"
        f"Центр: (0, 0)"
    )
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
    
    plt.tight_layout()
    
    # Сохраняем или показываем
    if filename:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Визуализация сохранена: {filename}")
    else:
        plt.show()


if __name__ == '__main__':
    # Загружаем конфигурацию
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(PROJECT_ROOT, 'tool', 'config.json')
    
    print("Загрузка конфигурации...")
    config = load_config(config_path)
    print_config(config)
    
    # Визуализируем
    print("\nПостроение визуализации...")
    output_path = os.path.join(PROJECT_ROOT, 'results', 'renders', 'config_visualization.png')
    visualize_config(config, filename=output_path)