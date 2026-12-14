import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.camera import K, DIST, W, H
from src.markers import object_points
import cv2

# Идеальная поза: без наклонов и смещений
roll, pitch, yaw = 0.0, 0.0, 0.0
tx, ty, tz = 0.0, 0.0, 1100.0

# Строим матрицу поворота и вектор трансляции
from src.camera import euler_to_rotation_matrix
R = euler_to_rotation_matrix(roll, pitch, yaw)
tvec = np.array([[tx], [ty], [tz]], dtype=np.float64)
rvec, _ = cv2.Rodrigues(R)

# Проецируем 3D точки в 2D (идеально, без шума)
image_points, _ = cv2.projectPoints(object_points, rvec, tvec, K, DIST)
pts = image_points.reshape(-1, 2)

# Создаём белый фон размером с кадр
fig, ax = plt.subplots(figsize=(13, 10))
ax.set_xlim(0, W)
ax.set_ylim(H, 0)  # инвертируем Y, чтобы (0,0) был в левом верхнем углу
ax.set_aspect('equal')
ax.set_facecolor('white')
ax.grid(True, alpha=0.3, color='gray')

# Рисуем центр кадра
ax.axvline(W/2, color='blue', linestyle='--', alpha=0.3, linewidth=1)
ax.axhline(H/2, color='blue', linestyle='--', alpha=0.3, linewidth=1)
ax.text(W/2 + 20, H/2 - 20, f'центр кадра\n({int(W/2)}, {int(H/2)})',
        color='blue', fontsize=9, alpha=0.7)

# Рисуем метки (крупные точки)
colors = ['red', 'green', 'orange', 'purple']
labels = ['метка 0\n(0, 50)', 'метка 1\n(0, 450)', 'метка 2\n(500, 100)', 'метка 3\n(500, 380)']

for i, (pt, color, label) in enumerate(zip(pts, colors, labels)):
    ax.plot(pt[0], pt[1], 'o', color=color, markersize=15, markeredgecolor='black', markeredgewidth=1.5)
    ax.annotate(label, xy=(pt[0], pt[1]), xytext=(pt[0] + 40, pt[1] - 40),
                fontsize=9, color=color, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

# Соединяем метки линиями (по порядку 0→1→3→2→0, чтобы получился четырёхугольник)
order = [0, 1, 3, 2, 0]
xs = [pts[i][0] for i in order]
ys = [pts[i][1] for i in order]
ax.plot(xs, ys, 'k-', linewidth=2, alpha=0.5)

# Подписываем расстояния между парами меток
pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
for i, j in pairs:
    p1, p2 = pts[i], pts[j]
    dist_px = np.linalg.norm(p1 - p2)
    mid_x = (p1[0] + p2[0]) / 2
    mid_y = (p1[1] + p2[1]) / 2
    ax.text(mid_x, mid_y, f'{dist_px:.0f} px',
            fontsize=10, color='black', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

ax.set_title(f'Идеальная поза: roll=pitch=yaw=0°, tx=ty=0, tz={tz:.0f} мм\n'
             f'Размер кадра: {int(W)}×{int(H)} px', fontsize=12)
ax.set_xlabel('u, пиксели')
ax.set_ylabel('v, пиксели')

plt.tight_layout()

# Сохраняем
os.makedirs('results/renders', exist_ok=True)
filename = 'results/renders/ideal_pose.png'
plt.savefig(filename, dpi=150, bbox_inches='tight')
print(f"Рендер сохранён: {filename}")
plt.show()