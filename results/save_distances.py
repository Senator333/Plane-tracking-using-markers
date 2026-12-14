import csv
import os
import numpy as np

def save_distances_to_csv(results, pairs_names, distances_3d, FX, filename='results/distances_data.csv'):
    """
    Сохраняет результаты экспериментов с расстояниями в CSV файл.
    """
    if not results:
        print("Нет данных для сохранения.")
        return

    if not os.path.isabs(filename):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        filename = os.path.join(project_root, filename)

    all_tz = np.array([r['tz'] for r in results])
    mean_scale = FX / np.mean(all_tz)

    csv_data = []
    for r in results:
        row = {
            'roll': r['roll'],
            'pitch': r['pitch'],
            'yaw': r['yaw'],
            'tx': r['tx'],
            'ty': r['ty'],
            'tz': r['tz'],
            'angle_error': r['angle_error'],
            'translation_error': r['translation_error'],
            'reproj_error': r['reproj_error'],
            'max_reproj_error': r['max_reproj_error'],
            'u_cm': r['u_cm'],
            'v_cm': r['v_cm'],
            'du_cm': r['du_cm'],
            'dv_cm': r['dv_cm'],
            'theta_deg': r['theta_deg'],
            'dtheta': r['dtheta']
        }

        for idx, name in enumerate(pairs_names):
            d2d = r['distances'][idx]
            d2d_mm = d2d / mean_scale
            deviation_pct = (d2d_mm - distances_3d[idx]) / distances_3d[idx] * 100

            short = name.replace('d(', '').replace(')', '').replace(',', '')
            row[f'd{short}_px'] = d2d
            row[f'd{short}_mm'] = d2d_mm
            row[f'dev{short}_pct'] = deviation_pct
        
        csv_data.append(row)
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    if csv_data:
        keys = csv_data[0].keys()
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(csv_data)
        
        print(f"\nДанные сохранены в {filename} ({len(csv_data)} строк)")
        print(f"Абсолютный путь: {os.path.abspath(filename)}")