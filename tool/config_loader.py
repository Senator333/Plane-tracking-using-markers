import json
import numpy as np
import os


def load_config(config_path):
    """
    Загружает конфигурацию из JSON-файла.
    
    Args:
        config_path: путь к JSON-файлу конфигурации
    
    Returns:
        Словарь с параметрами:
        - plane_width: ширина плоскости (мм)
        - plane_height: высота плоскости (мм)
        - marker_positions: массив (N, 2) с координатами меток (мм)
        - camera: словарь с параметрами камеры
    """
    # Проверяем, что файл существует
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Конфигурационный файл не найден: {config_path}")
    
    # Загружаем JSON
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # Извлекаем параметры плоскости
    plane_width = config['plane']['width']
    plane_height = config['plane']['height']
    
    # Извлекаем координаты меток
    markers = config['markers']
    marker_positions = np.array([[m['x'], m['y']] for m in markers], dtype=np.float64)
    
    # Извлекаем параметры камеры
    camera = {
        'fx': config['camera']['fx'],
        'fy': config['camera']['fy'],
        'cx': config['camera']['cx'],
        'cy': config['camera']['cy'],
        'dist': np.array(config['camera']['dist'], dtype=np.float64),
        'width': config['camera']['width'],
        'height': config['camera']['height']
    }

        # Извлекаем параметры симуляции
    simulation = config.get('simulation', {
        'grid_size': [600.0, 600.0],
        'grid_step': 10.0,
        'num_trials': 150,
        'seed': 42
    })

    vibration = config.get('vibration', {
        'roll_range': [-1.0, 1.0], 'pitch_range': [-1.0, 1.0], 'yaw_range': [-1.0, 1.0],
        'tx_range': [-30.0, 30.0], 'ty_range': [-30.0, 30.0],
        'tz_mean': 1100.0, 'tz_std': 0.5
    })
    
    # НОВОЕ: Извлекаем шум
    noise_std = config.get('noise_std', 0.5)
    
    # Валидация
    if len(marker_positions) < 3:
        raise ValueError(f"Нужно минимум 3 метки, получено: {len(marker_positions)}")
    
    # Проверяем, что метки внутри плоскости (с небольшим запасом)
    half_w = plane_width / 2
    half_h = plane_height / 2
    for i, (x, y) in enumerate(marker_positions):
        if abs(x) > half_w * 1.1 or abs(y) > half_h * 1.1:
            print(f"⚠️  Предупреждение: метка {i} ({x}, {y}) находится за пределами плоскости")
    
    return {
        'plane_width': plane_width,
        'plane_height': plane_height,
        'marker_positions': marker_positions,
        'camera': camera,
        'vibration': vibration,
        'noise_std': noise_std,
        'simulation': simulation
    }


def print_config(config):
    """Выводит конфигурацию на экран."""
    print("=" * 60)
    print("ЗАГРУЖЕНА КОНФИГУРАЦИЯ")
    print("=" * 60)
    print(f"Размер плоскости: {config['plane_width']} × {config['plane_height']} мм")
    print(f"Количество меток: {len(config['marker_positions'])}")
    print("\nПоложение меток (мм):")
    for i, (x, y) in enumerate(config['marker_positions']):
        print(f"  Метка {i}: ({x:7.1f}, {y:7.1f})")
    
    # Вывод параметров камеры
    cam = config['camera']
    print(f"\nПараметры камеры:")
    print(f"  Фокусное расстояние: FX={cam['fx']:.1f}, FY={cam['fy']:.1f} px")
    print(f"  Центр кадра: CX={cam['cx']:.1f}, CY={cam['cy']:.1f} px")
    print(f"  Разрешение: {cam['width']} × {cam['height']} px")
    print(f"  Дисторсия: {cam['dist']}")

    vib = config['vibration']
    print(f"\nСтепени свободы плоскости (вибрации):")
    print(f"  Углы: roll={vib['roll_range']}°, pitch={vib['pitch_range']}°, yaw={vib['yaw_range']}°")
    print(f"  Смещения: tx={vib['tx_range']} мм, ty={vib['ty_range']} мм")
    print(f"  Расстояние: tz={vib['tz_mean']} ± {vib['tz_std']} мм")
    print(f"Шум детекции меток: {config['noise_std']} px")

        # Вывод параметров симуляции
    sim = config['simulation']
    print(f"\nПараметры симуляции:")
    print(f"  Размер сетки: {sim['grid_size'][0]}×{sim['grid_size'][1]} мм")
    print(f"  Шаг сетки: {sim['grid_step']} мм")
    print(f"  Испытаний на точку: {sim['num_trials']}")
    print(f"  Seed: {sim['seed']}")

    print("=" * 60)


# Тестовый запуск
if __name__ == '__main__':
    # Путь к конфигу (относительно корня проекта)
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(PROJECT_ROOT, 'tool', 'config.json')
    
    # Загружаем конфигурацию
    config = load_config(config_path)
    
    # Выводим на экран
    print_config(config)