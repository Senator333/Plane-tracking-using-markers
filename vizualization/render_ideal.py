import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.camera import K, DIST, W, H, FX, FY, CX, CY, euler_to_rotation_matrix
from src.markers import object_points, LAYOUT, MARKER_SIZE
import cv2


def render_pose(roll, pitch, yaw, tx, ty, tz, title, filename):
    """Рендер одной позы с наложением идеальной для сравнения."""
    
    # === Идеальная поза (для сравнения) ===
    R_ideal = euler_to_rotation_matrix(0, 0, 0)
    tvec_ideal = np.array([[0], [0], [1100]], dtype=np.float64)
    rvec_ideal, _ = cv2.Rodrigues(R_ideal)
    pts_ideal, _ = cv2.projectPoints(object_points, rvec_ideal, tvec_ideal, K, DIST)
    pts_ideal = pts_ideal.reshape(-1, 2)
    
    # === Возмущённая поза ===
    R = euler_to_rotation_matrix(roll, pitch, yaw)
    tvec = np.array([[tx], [ty], [tz]], dtype=np.float64)
    rvec, _ = cv2.Rodrigues(R)
    pts, _ = cv2.projectPoints(object_points, rvec, tvec, K, DIST)
    pts = pts.reshape(-1, 2)
    
    # === Теоретические расстояния ===
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    pairs_names = ['d(0,1)', 'd(0,2)', 'd(0,3)', 'd(1,2)', 'd(1,3)', 'd(2,3)']
    distances_3d = [np.linalg.norm(object_points[i] - object_points[j]) for i, j in pairs]
    
    # === Вычисляем метрики для возмущённой позы ===
    mean_scale = FX / tz
    distances_px = []
    for i, j in pairs:
        distances_px.append(np.linalg.norm(pts[i] - pts[j]))
    distances_mm = [d / mean_scale for d in distances_px]
    deviations_pct = [(d - d3d) / d3d * 100 for d, d3d in zip(distances_mm, distances_3d)]
    
    u_cm = np.mean(pts[:, 0])
    v_cm = np.mean(pts[:, 1])
    theta_deg = np.degrees(np.arctan2(pts[3, 1] - pts[0, 1], pts[3, 0] - pts[0, 0]))
    
    # === Идеальные метрики ===
    ideal_tz = 1100.0
    ideal_u_cm = FX * np.mean(object_points[:, 0]) / ideal_tz + CX
    ideal_v_cm = FY * np.mean(object_points[:, 1]) / ideal_tz + CY
    pts_0_ideal = np.array([FX * object_points[0, 0] / ideal_tz + CX,
                            FY * object_points[0, 1] / ideal_tz + CY])
    pts_3_ideal = np.array([FX * object_points[3, 0] / ideal_tz + CX,
                            FY * object_points[3, 1] / ideal_tz + CY])
    theta_ideal = np.degrees(np.arctan2(pts_3_ideal[1] - pts_0_ideal[1],
                                        pts_3_ideal[0] - pts_0_ideal[0]))
    
    # === Рисуем ===
    fig, ax = plt.subplots(figsize=(13, 10))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect('equal')
    ax.set_facecolor('#f5f5f5')
    ax.grid(True, alpha=0.3, color='gray')
    
    # Центр кадра
    ax.axvline(CX, color='blue', linestyle='--', alpha=0.4, linewidth=1)
    ax.axhline(CY, color='blue', linestyle='--', alpha=0.4, linewidth=1)
    
    # Идеальная поза (серый пунктир)
    order = [0, 1, 3, 2, 0]
    xs_ideal = [pts_ideal[i][0] for i in order]
    ys_ideal = [pts_ideal[i][1] for i in order]
    ax.plot(xs_ideal, ys_ideal, color='gray', linestyle=':', linewidth=2, alpha=0.6, zorder=2)
    for pt in pts_ideal:
        ax.plot(pt[0], pt[1], 'o', color='gray', markersize=6, alpha=0.5, zorder=4)
    
    # Возмущённая поза (цветная)
    colors = ['red', 'green', 'orange', 'purple']
    for i, (pt, color) in enumerate(zip(pts, colors)):
        ax.plot(pt[0], pt[1], 'o', color=color, markersize=10,
                markeredgecolor='black', markeredgewidth=1.2, zorder=5)
        x3d, y3d = LAYOUT[i]
        ax.annotate(f'#{i}',
                    xy=(pt[0], pt[1]),
                    xytext=(pt[0] + 40, pt[1] - 40),
                    fontsize=8, color=color, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.2))
    
    xs = [pts[i][0] for i in order]
    ys = [pts[i][1] for i in order]
    ax.plot(xs, ys, 'k-', linewidth=2.5, alpha=0.7, zorder=3)
    
    # Расстояния (сдвиг от центра масс наружу)
    cm_x = np.mean(pts[:, 0])
    cm_y = np.mean(pts[:, 1])
    offset_px = 90
    
    for (i, j), name, d3d, d_px, d_mm, dev_pct in zip(
            pairs, pairs_names, distances_3d, distances_px, distances_mm, deviations_pct):
        p1, p2 = pts[i], pts[j]
        mid_x = (p1[0] + p2[0]) / 2
        mid_y = (p1[1] + p2[1]) / 2
        dx = mid_x - cm_x
        dy = mid_y - cm_y
        length = np.sqrt(dx**2 + dy**2)
        if length > 0:
            dx /= length
            dy /= length
        label_x = mid_x + dx * offset_px
        label_y = mid_y + dy * offset_px
        
        # Цвет подписи зависит от отклонения
        color = 'red' if abs(dev_pct) > 2 else 'black'
        ax.text(label_x, label_y, f'{name}\n{d_px:.0f} px\n{d_mm:.1f} мм\n({dev_pct:+.2f}%)',
                fontsize=7, color=color, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.85),
                ha='center', va='center', zorder=4)
        ax.plot([mid_x, label_x], [mid_y, label_y], 'k-', linewidth=0.5, alpha=0.4, zorder=3)
    
    # Угол диагонали
    ax.annotate('', xy=pts[3], xytext=pts[0],
                arrowprops=dict(arrowstyle='->', color='magenta', lw=2.5))
    t = 0.75
    label_x = pts[0][0] + t * (pts[3][0] - pts[0][0])
    label_y = pts[0][1] + t * (pts[3][1] - pts[0][1])
    dx_arrow = pts[3][0] - pts[0][0]
    dy_arrow = pts[3][1] - pts[0][1]
    length_arrow = np.sqrt(dx_arrow**2 + dy_arrow**2)
    perp_x = dy_arrow / length_arrow * 25
    perp_y = -dx_arrow / length_arrow * 25
    ax.text(label_x + perp_x, label_y + perp_y,
            f'θ = {theta_deg:.2f}°\n(Δ{theta_deg - theta_ideal:+.2f}°)',
            color='magenta', fontsize=9, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    # Центр масс
    ax.plot(u_cm, v_cm, 'k+', markersize=20, markeredgewidth=2)
    ax.text(u_cm - 20, v_cm + 30,
            f'ЦМ\n(Δu={u_cm - ideal_u_cm:+.1f},\nΔv={v_cm - ideal_v_cm:+.1f})',
            color='black', fontsize=8, horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Список теоретических расстояний
    text_lines = [f'{name}: {d3d:.1f} мм' for name, d3d in zip(pairs_names, distances_3d)]
    text_block = '\n'.join(text_lines)
    ax.text(80, 80, 'Теоретические 3D-расстояния:\n' + text_block,
            fontsize=9, color='black', fontweight='bold',
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
    
    # Легенда
    ax.plot([], [], color='gray', linestyle=':', linewidth=2, label='Идеальная поза')
    ax.plot([], [], 'k-', linewidth=2.5, label='Возмущённая поза')
    ax.legend(loc='lower left', fontsize=9)
    
    # Заголовок
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('u, пиксели')
    ax.set_ylabel('v, пиксели')
    
    plt.tight_layout()
    os.makedirs('results/renders', exist_ok=True)
    filepath = os.path.join('results/renders', filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"Сохранён: {filepath}")
    plt.close()


# === Серия рендеров ===
print("Генерация серии рендеров...\n")

render_pose(
    roll=0, pitch=0, yaw=0, tx=0, ty=0, tz=1100,
    title='Идеальная поза: roll=pitch=yaw=0°, tx=ty=0, tz=1100 мм',
    filename='01_ideal.png'
)

render_pose(
    roll=2, pitch=0, yaw=0, tx=0, ty=0, tz=1100,
    title='Только roll = +2° (наклон влево-вправо)',
    filename='02_roll.png'
)

render_pose(
    roll=0, pitch=2, yaw=0, tx=0, ty=0, tz=1100,
    title='Только pitch = +2° (наклон вперёд-назад)',
    filename='03_pitch.png'
)

render_pose(
    roll=0, pitch=0, yaw=2, tx=0, ty=0, tz=1100,
    title='Только yaw = +2° (поворот вокруг вертикали)',
    filename='04_yaw.png'
)

render_pose(
    roll=0, pitch=0, yaw=0, tx=50, ty=0, tz=1100,
    title='Только tx = +50 мм (сдвиг вправо)',
    filename='05_tx.png'
)

render_pose(
    roll=0, pitch=0, yaw=0, tx=0, ty=50, tz=1100,
    title='Только ty = +50 мм (сдвиг вниз)',
    filename='06_ty.png'
)

render_pose(
    roll=0, pitch=0, yaw=0, tx=0, ty=0, tz=1000,
    title='Только tz = 1000 мм (приближение на 100 мм)',
    filename='07_tz.png'
)

render_pose(
    roll=1, pitch=0.5, yaw=0.5, tx=15, ty=-10, tz=1050,
    title='Комбинация: roll=1°, pitch=0.5°, yaw=0.5°, tx=15, ty=−10, tz=1050',
    filename='08_combined.png'
)

print("\nВсе рендеры сохранены в results/renders/")