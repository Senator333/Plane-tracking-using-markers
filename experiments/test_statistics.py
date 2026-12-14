import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pnp_core import run_single_test
from src.markers import object_points
from src.camera import FX, FY, CX, CY
from results.save_distances import save_distances_to_csv

pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
pairs_names = ['d(0,1)', 'd(0,2)', 'd(0,3)', 'd(1,2)', 'd(1,3)', 'd(2,3)']

distances_3d = []
for i, j in pairs:
    dist = np.linalg.norm(object_points[i] - object_points[j])
    distances_3d.append(dist)

print("Теоретические 3D-расстояния между центрами меток (мм):")
for name, d3d in zip(pairs_names, distances_3d):
    print(f"  {name}: {d3d:.1f} мм")

ideal_tz = 1100.0
ideal_u_cm = FX * np.mean(object_points[:, 0]) / ideal_tz + CX
ideal_v_cm = FY * np.mean(object_points[:, 1]) / ideal_tz + CY
print(f"\nИдеальный центр масс меток (при tx=ty=0, tz={ideal_tz}):")
print(f"  u_ideal = {ideal_u_cm:.1f} px, v_ideal = {ideal_v_cm:.1f} px")

pts_0_ideal = np.array([FX * object_points[0, 0] / ideal_tz + CX, FY * object_points[0, 1] / ideal_tz + CY])
pts_3_ideal = np.array([FX * object_points[3, 0] / ideal_tz + CX, FY * object_points[3, 1] / ideal_tz + CY])
theta_ideal = np.degrees(np.arctan2(pts_3_ideal[1] - pts_0_ideal[1], pts_3_ideal[0] - pts_0_ideal[0]))
print(f"  theta_ideal = {theta_ideal:.2f}°")

num_tests = 500
results = []

for i in range(num_tests):
    roll = np.random.uniform(-1, 1)
    pitch = np.random.uniform(-1, 1)
    yaw = np.random.uniform(-1, 1)
    tx = np.random.uniform(-30, 30)
    ty = np.random.uniform(-30, 30)
    tz = np.random.uniform(1100, 1101)

    result = run_single_test(object_points, roll, pitch, yaw, tx, ty, tz)

    if result['status'] == 'ok':
        pts_2d = result['image_points'].reshape(-1, 2)

        u_cm = np.mean(pts_2d[:, 0])
        v_cm = np.mean(pts_2d[:, 1])
        du_cm = u_cm - ideal_u_cm
        dv_cm = v_cm - ideal_v_cm

        theta_deg = np.degrees(np.arctan2(pts_2d[3, 1] - pts_2d[0, 1], pts_2d[3, 0] - pts_2d[0, 0]))
        dtheta = theta_deg - theta_ideal

        distances = []
        for i, j in pairs:
            dist = np.linalg.norm(pts_2d[i] - pts_2d[j])
            distances.append(dist)

        result['distances'] = distances
        result['u_cm'] = u_cm
        result['v_cm'] = v_cm
        result['du_cm'] = du_cm
        result['dv_cm'] = dv_cm
        result['roll'] = roll
        result['pitch'] = pitch
        result['yaw'] = yaw
        result['tx'] = tx
        result['ty'] = ty
        result['tz'] = tz
        result['theta_deg'] = theta_deg
        result['dtheta'] = dtheta
        results.append(result)

print(f"\nУспешных тестов: {len(results)} из {num_tests}")

if len(results) > 0:
    angle_errors = [r['angle_error'] for r in results]
    translation_error = [r['translation_error'] for r in results]
    reproj_error = [r['reproj_error'] for r in results]
    max_reproj_error = [r['max_reproj_error'] for r in results]
    all_distances = np.array([r['distances'] for r in results])
    all_tz = np.array([r['tz'] for r in results])

    print(f"Угловая ошибка: среднее={np.mean(angle_errors):.4f}, макс={np.max(angle_errors):.4f}")
    print(f"Ошибка трансляции: среднее={np.mean(translation_error):.4f}, макс={np.max(translation_error):.4f}")
    print(f"Репроекц. ошибка: среднее={np.mean(reproj_error):.4f}, макс={np.max(reproj_error):.4f}")

    mean_scale = FX / np.mean(all_tz)
    print(f"\nСреднее расстояние до камеры: {np.mean(all_tz):.1f} мм")
    print(f"Средний масштаб проекции: {mean_scale:.3f} px/мм")

    print("\nРасстояния между центрами меток:")
    print(f"{'пара':8} {'3D, мм':>10} {'2D, px (ср)':>14} {'2D, px (std)':>13} {'2D→мм (оценка)':>16} {'отклонение':>12}")
    print("-" * 78)
    for idx, name in enumerate(pairs_names):
        d3d = distances_3d[idx]
        d2d_mean = np.mean(all_distances[:, idx])
        d2d_std = np.std(all_distances[:, idx])
        d2d_as_mm = d2d_mean / mean_scale
        deviation = (d2d_as_mm - d3d) / d3d * 100
        print(f"{name:8} {d3d:10.1f} {d2d_mean:14.1f} {d2d_std:13.2f} {d2d_as_mm:16.1f} {deviation:11.2f}%")

    all_u_cm = np.array([r['u_cm'] for r in results])
    all_v_cm = np.array([r['v_cm'] for r in results])
    all_du_cm = np.array([r['du_cm'] for r in results])
    all_dv_cm = np.array([r['dv_cm'] for r in results])

    print("\nЦентр масс меток в кадре:")
    print(f"  u_cm: среднее={np.mean(all_u_cm):.1f} px (идеальный={ideal_u_cm:.1f}), std={np.std(all_u_cm):.2f}")
    print(f"  v_cm: среднее={np.mean(all_v_cm):.1f} px (идеальный={ideal_v_cm:.1f}), std={np.std(all_v_cm):.2f}")
    print(f"  du_cm: среднее={np.mean(all_du_cm):.2f} px, std={np.std(all_du_cm):.2f}  (чувствителен к tx)")
    print(f"  dv_cm: среднее={np.mean(all_dv_cm):.2f} px, std={np.std(all_dv_cm):.2f}  (чувствителен к ty)")

    all_theta = np.array([r['theta_deg'] for r in results])
    all_dtheta = np.array([r['dtheta'] for r in results])

    print(f"\nОриентация диагонали (метки 0→3):")
    print(f"  theta: среднее={np.mean(all_theta):.2f}° (идеальный={theta_ideal:.2f}°), std={np.std(all_theta):.2f}°")
    print(f"  dtheta: среднее={np.mean(all_dtheta):.2f}°, std={np.std(all_dtheta):.2f}°  (чувствителен к yaw)")

    save_distances_to_csv(results, pairs_names, distances_3d, FX)