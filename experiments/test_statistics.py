import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pnp_core import run_single_test
from src.markers import object_points

num_tests = 500
results = []

for i in range (num_tests):
    roll = np.random.uniform(-1, 1)
    pitch = np.random.uniform(-1, 1)
    yaw = np.random.uniform(-1, 1)
    tx = np.random.uniform(-30, 30)
    ty = np.random.uniform(-30, 30)
    tz = np.random.uniform(1100, 1200)
    
    result = run_single_test(object_points, roll, pitch, yaw, tx, ty, tz)
    
    if result['status'] == 'ok':
        results.append(result)

print(f"Успешных тестов: {len(results)} из {num_tests}")

if len(results) > 0:
    angle_errors = [r['angle_error'] for r in results]
    translation_error = [r['translation_error'] for r in results]
    reproj_error = [r['reproj_error'] for r in results]
    max_reproj_error = [r['max_reproj_error'] for r in results]
    
    print(f"Угловая ошибка: среднее={np.mean(angle_errors):.4f}, макс={np.max(angle_errors):.4f}")
    print(f"Ошибка трансляции: среднее={np.mean(translation_error):.4f}, макс={np.max(translation_error):.4f}")
    print(f"Репроекц. ошибка: среднее={np.mean(reproj_error):.4f}, макс={np.max(reproj_error):.4f}")