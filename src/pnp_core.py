import numpy as np
import cv2
from .camera import K, DIST, W, H, euler_to_rotation_matrix

def run_single_test(object_points, roll, pitch, yaw, tx, ty, tz, noise_std=0.5):
    R_true = euler_to_rotation_matrix(roll, pitch, yaw)
    tvec_true = np.array([[tx], [ty], [tz]], dtype=np.float64)
    rvec_true, _ = cv2.Rodrigues(R_true)

    image_points, _ = cv2.projectPoints(object_points, rvec_true, tvec_true, K, DIST)

    pts_2d = image_points.reshape(-1, 2)
    inside = np.all((pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < W) & 
                    (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < H))
    if not inside:
        x_min, x_max = pts_2d[:, 0].min(), pts_2d[:, 0].max()
        y_min, y_max = pts_2d[:, 1].min(), pts_2d[:, 1].max()
        print(f"  OUT_OF_FRAME: X=[{x_min:.0f}, {x_max:.0f}], Y=[{y_min:.0f}, {y_max:.0f}]")
        return {'status': 'out_of_frame'}

    noise = np.random.normal(0, noise_std, image_points.shape)
    image_points_noisy = image_points + noise

    ret, rvec_est, tvec_est = cv2.solvePnP(object_points, image_points_noisy, K, DIST)
    if not ret:
        return {'status': 'pnp_failed'}

    R_est, _ = cv2.Rodrigues(rvec_est)
    R_diff = R_true.T @ R_est
    trace = np.clip(np.trace(R_diff), -1.0, 3.0)
    angle_error_deg = np.degrees(np.arccos((trace - 1) / 2))
    translation_error = np.linalg.norm(tvec_true - tvec_est)

    reprojected_points, _ = cv2.projectPoints(object_points, rvec_est, tvec_est, K, DIST)
    pointwise_errors = np.linalg.norm(image_points_noisy - reprojected_points, axis=-1)

    return {'status': 'ok',
            'angle_error': angle_error_deg,
            'translation_error': translation_error,
            'reproj_error': np.mean(pointwise_errors),
            'max_reproj_error': np.max(pointwise_errors),
            'image_points': image_points_noisy}

if __name__ == '__main__':
    from .markers import object_points

    result = run_single_test(object_points, 0, 0, 0, 0, 0, 600, noise_std=0.5)
    print("Тест 1 (базовый):", result)

    result = run_single_test(object_points, 10, 5, 0, 50, 0, 600, noise_std=0.5)
    print("Тест 2 (с наклоном):", result)

    result = run_single_test(object_points, 20, 20, 0, 200, 100, 600, noise_std=0.5)
    print("Тест 3 (за кадром):", result)