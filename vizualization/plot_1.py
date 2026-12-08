import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re

# Добавляем корень проекта в путь
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Читаем данные
data = pd.read_csv('results/data.csv', encoding='utf-8')

print(f"Загружено {len(data)} записей")
print(f"Конфигурации: {data['layout'].unique()}")

# Параметры для анализа
params = ['roll', 'pitch', 'yaw', 'tx', 'ty', 'tz']
param_labels = {
    'roll': 'Roll, °',
    'pitch': 'Pitch, °',
    'yaw': 'Yaw, °',
    'tx': 'Tx, мм',
    'ty': 'Ty, мм',
    'tz': 'Tz, мм'
}

# Метрики для анализа
metrics = ['angle_error', 'translation_error', 'reproj_error']
metric_labels = {
    'angle_error': 'Угловая ошибка, °',
    'translation_error': 'Ошибка трансляции, мм',
    'reproj_error': 'Репроекционная ошибка, px'
}

# Фильтруем только успешные тесты
data_ok = data[data['status'] == 'ok']

def sanitize_filename(name):
    """Превращает имя конфигурации в валидное имя файла."""
    # Убираем скобки, заменяем пробелы и спецсимволы на _
    name = re.sub(r'[^\w\s-]', '', name)  # убираем скобки и т.п.
    name = name.strip().replace(' ', '_')
    return name

# Группируем данные по конфигурации
grouped = data_ok.groupby('layout')

print(f"\nПостроение графиков для {len(grouped)} конфигураций...\n")

for layout_name, group_data in grouped:
    print(f"  Обработка: {layout_name} ({len(group_data)} тестов)")
    
    # Создаём фигуру 3x6
    fig, axes = plt.subplots(3, 6, figsize=(20, 10))
    
    # Для каждой метрики и параметра строим scatter plot
    for i, metric in enumerate(metrics):
        for j, param in enumerate(params):
            ax = axes[i, j]
            x = group_data[param]
            y = group_data[metric]
            
            ax.scatter(x, y, alpha=0.3, s=10, edgecolors='none')
            
            # Подписи только для крайних графиков
            if i == 2:  # нижняя строка
                ax.set_xlabel(param_labels[param])
            if j == 0:  # левый столбец
                ax.set_ylabel(metric_labels[metric])
            
            # Заголовок только для верхней строки
            if i == 0:
                ax.set_title(param_labels[param], fontsize=10)
            
            ax.grid(True, alpha=0.3)
    
    # Общий заголовок с именем конфигурации
    fig.suptitle(f'Конфигурация: {layout_name}', fontsize=14, y=1.02)
    
    plt.tight_layout()
    
    # Сохраняем в файл
    safe_name = sanitize_filename(layout_name)
    filename = f'results/errors_vs_params_{safe_name}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"    Сохранено: {filename}")
    
    plt.close()  # Закрываем фигуру, чтобы не забивать память

print("\nВсе графики сохранены в папке results/")
print("Откройте файлы для просмотра.")