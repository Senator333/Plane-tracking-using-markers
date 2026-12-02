import numpy as np
import cv2

def marker_corners_3d(center_xy, size):
    cx, cy = center_xy
    h = size / 2.0
    return np.array([
        [cx - h, cy - h, 0.0],
        [cx + h, cy - h, 0.0],
        [cx + h, cy + h, 0.0],
        [cx - h, cy + h, 0.0]], dtype=np.float64)


def euler_to_rotation_matrix(roll_deg, pitch_deg, yaw_deg):
    roll = np.radians(roll_deg)
    pitch = np.radians(pitch_deg)
    yaw = np.radians(yaw_deg)

    Rx = np.array([[1, 0, 0],
                   [0, np.cos(roll), -np.sin(roll)],
                   [0, np.sin(roll), np.cos(roll)]])

    Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                   [0, 1, 0],
                   [-np.sin(pitch), 0, np.cos(pitch)]])

    Rz= np.array([[np.cos(yaw), -np.sin(yaw), 0],
                  [np.sin(yaw), np.cos(yaw), 0],
                  [0, 0, 1]])

    R = Rz @ Ry @ Rx
    return R

K = np.array([[2200., 0., 1296.],
              [0., 2200., 972.],
              [0., 0., 1.]])

dist = np.array([-0.10, 0.05, 0., 0., 0.])  # дисторсия

W, H = 2592.0, 1944.0

MARKER_SIZE = 50.0
LAYOUT = { 0: (-150.0, -150.0),
          1: ( 150.0, -150.0),
          2: ( 150.0,  150.0),
          3: (-150.0,  150.0),
}

object_points = np.vstack([
    marker_corners_3d(LAYOUT[mid], MARKER_SIZE) for mid in sorted(LAYOUT)
]) 

roll_true = 0.0
pitch_true = 0.0
yaw_true = 0.0

tx_true = 0.0
ty_true = 0.0
tz_true = 600.0

R_true = euler_to_rotation_matrix(roll_true, pitch_true, yaw_true)
tvec_true = np.array([[tx_true], [ty_true], [tz_true]], dtype=np.float64)

rvec_true, _ = cv2.Rodrigues(R_true)

print("Ground Truth:")
print(f"  Поворот (градусы): roll={roll_true}, pitch={pitch_true}, yaw={yaw_true}")
print(f"  Смещение (мм): tx={tx_true}, ty={ty_true}, tz={tz_true}")
print(f"  rvec_true: {rvec_true.flatten()}")
print(f"  tvec_true: {tvec_true.flatten()}")

image_points, _ = cv2.projectPoints(
    object_points,
    rvec_true,
    tvec_true,
    K,
    dist
)

print(f"\nПроекция 3D точек в 2D:")
print(f"  Форма image_points: {image_points.shape}")
print(f"  Первые 3 точки (u, v):\n{image_points[:3].reshape(-1, 2)}")

pts_2d = image_points.reshape(-1, 2)
inside = np.all((pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < W) &
                (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < H))

print(f"\nВсе точки в кадре: {inside}")
if not inside:
    print("  ВНИМАНИЕ: часть точек вне кадра!")
    print(f"  Диапазон X: [{pts_2d[:, 0].min():.1f}, {pts_2d[:, 0].max():.1f}]")
    print(f"  Диапазон Y: [{pts_2d[:, 1].min():.1f}, {pts_2d[:, 1].max():.1f}]")

noise_std = 0.5
noise = np.random.normal(0, noise_std, image_points.shape)
image_points_noisy = image_points + noise

ret, rvec_est, tvec_est = cv2.solvePnP(
    object_points,
    image_points_noisy,
    K,
    dist,
    flags=cv2.SOLVEPNP_ITERATIVE
)

print(f"\nВосстановленная поза:")
print(f"  rvec_est: {rvec_est.flatten()}")
print(f"  tvec_est: {tvec_est.flatten()}")

# Преобразуем rvec обратно в матрицы поворота
R_est, _ = cv2.Rodrigues(rvec_est)

# Ошибка поворота (в градусах)
R_diff = R_true.T @ R_est
trace = np.trace(R_diff)
# Ограничиваем trace для безопасности (из-за численных ошибок)
trace = np.clip(trace, -1.0, 3.0)
angle_error_rad = np.arccos((trace - 1) / 2)
angle_error_deg = np.degrees(angle_error_rad)

# Ошибка трансляции (в мм)
translation_error = np.linalg.norm(tvec_true - tvec_est)

# Репроециционная ошибка (в пикселях)
reprojected_points, _ = cv2.projectPoints(
    object_points, rvec_est, tvec_est, K, dist
)

# Считаем евклидово расстояние для КАЖДОЙ точки отдельно (axis=-1 означает последний измерение, т.е. [x, y])
# Сравниваем с зашумленными точками, так как PnP оптимизировал позу именно под них
pointwise_errors = np.linalg.norm(image_points_noisy - reprojected_points, axis=-1)

# Теперь это массив из 16 чисел. Берем среднее и максимальное значение
mean_reprojection_error = np.mean(pointwise_errors)
max_reprojection_error = np.max(pointwise_errors)

print(f"\nОшибка восстановления:")
print(f"  Угловая ошибка: {angle_error_deg:.6f} градусов")
print(f"  Ошибка трансляции: {translation_error:.6f} мм")
print(f"  Средняя репроекционная ошибка: {mean_reprojection_error:.4f} пикселей")
print(f"  Максимальная репроекционная ошибка: {max_reprojection_error:.4f} пикселей")