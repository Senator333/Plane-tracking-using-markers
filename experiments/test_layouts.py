import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pnp_core import run_single_test
from src.markers import marker_corners_3d
from results.results_to_csv import save_to_csv

MARKER_SIZE = 50.0

LAYOUT_X = {0: (-150.0, -150.0),
            1: (150.0, -150.0),
            2: (150.0, 150.0),
            3: (-150.0, 150.0)}

LAYOUT_X_PLUS = {0: (-150.0, 0.0),
                 1: (0.0, -150.0),
                 2: (150.0, 0.0),
                 3: (0.0, 150.0)}

LAYOUT_DX = {0: (-150.0, 150.0),
             1: (150.0, -150.0)}

LAYOUT_DXR = {0: (-150.0, -150.0),
              1: (150.0, 150.0)}

LAYOUT_DX_PLUS = {0: (-150.0, 0.0),
                  1: (150.0, 0.0)}

LAYOUT_DXR_PLUS = {0: (0.0, -150.0),
                   1: (0.0, 150.0)}

LAYOUT_ORU = {0: (150.0, 150.0)}

LAYOUT_ORD = {0: (150.0, -150.0)}

LAYOUT_OLU = {0: (-150.0, 150.0)}

LAYOUT_OLD = {0: (-150.0, -150.0)}

LAYOUT_TU = {0: (0.0, -150.0),
             1: (75.0, 150.0),
             2: (-75.0, 150.0)}

LAYOUT_TR = {0: (-150.0, 0.0),
             1: (150.0, -75.0),
             2: (150.0, 75.0)}

LAYOUT_TD = {0: (0.0, 150.0),
             1: (75.0, -150.0),
             2: (-75.0, -150.0)}

LAYOUT_TL = {0: (150.0, 0.0),
             1: (-150.0, -75.0),
             2: (-150.0, 75.0)}

def build_object_points(layout):
    return np.vstack([marker_corners_3d(layout[mid], MARKER_SIZE) for mid in sorted(layout)])

configs = {'X (4 угла)': build_object_points(LAYOUT_X),
           'X+ (4 плюс)': build_object_points(LAYOUT_X_PLUS),
           'DX (2 диаг.)': build_object_points(LAYOUT_DX),
           'DXR (2 диаг. обратн.)': build_object_points(LAYOUT_DXR),
           'DX+ (2 горизонт.)': build_object_points(LAYOUT_DX_PLUS),
           'DXR+ (2 вертик.)': build_object_points(LAYOUT_DXR_PLUS),
           'ORU (1 прав.верх)': build_object_points(LAYOUT_ORU),
           'ORD (1 прав.низ)': build_object_points(LAYOUT_ORD),
           'OLU (1 лев.верх)': build_object_points(LAYOUT_OLU),
           'OLD (1 лев.низ)': build_object_points(LAYOUT_OLD),
           'TU (треуг. верх)': build_object_points(LAYOUT_TU),
           'TR (треуг. прав)': build_object_points(LAYOUT_TR),
           'TD (треуг. низ)': build_object_points(LAYOUT_TD),
           'TL (треуг. лев)': build_object_points(LAYOUT_TL)}

num_tests = 1000
noise_std = 0.5

all_data = []

for name, obj_pts in configs.items():
    print(f"\n--- Конфигурация {name} ({obj_pts.shape[0]} точек) ---")
    
    results = []
    for i in range(num_tests):
        roll = np.random.uniform(-10, 10)
        pitch = np.random.uniform(-10, 10)
        yaw = np.random.uniform(-10, 10)
        tx = np.random.uniform(-50, 50)
        ty = np.random.uniform(-50, 50)
        tz = np.random.uniform(550, 650)
        
        result = run_single_test(obj_pts, roll, pitch, yaw, tx, ty, tz, noise_std)
        
        if result['status'] == 'ok':
            result['layout'] = name
            result['roll'] = roll
            result['pitch'] = pitch
            result['yaw'] = yaw
            result['tx'] = tx
            result['ty'] = ty
            result['tz'] = tz
            results.append(result)
            all_data.append(result)

    success_rate = len(results) / num_tests * 100
    print(f"Успешных: {len(results)}/{num_tests} ({success_rate:.1f}%)")
    
    if results:
        angle_errors = [r['angle_error'] for r in results]
        translation_errors = [r['translation_error'] for r in results]
        reproj_errors = [r['reproj_error'] for r in results]
        
        print(f"Угловая ошибка: ср={np.mean(angle_errors):.4f}°, макс={np.max(angle_errors):.4f}°")
        print(f"Ошибка трансляции: ср={np.mean(translation_errors):.4f} мм, макс={np.max(translation_errors):.4f} мм")
        print(f"Репроекц. ошибка: ср={np.mean(reproj_errors):.4f} px, макс={np.max(reproj_errors):.4f} px")
    else:
        print("Ни один тест не прошёл успешно!")

save_to_csv(all_data, 'results/data.csv')