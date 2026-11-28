"""Projection and class mapping from the BEVHeight R40 evaluator (MIT)."""

import json
import math
from pathlib import Path

import numpy as np


_BASE_CLASSES = {
    'car': 'Car',
    'van': 'Car',
    'pedestrian': 'Pedestrian',
    'bicycle': 'Cyclist',
    'trailer': 'Cyclist',
    'motorcycle': 'Cyclist',
}
CLASS_MAP = {
    'dair': {**_BASE_CLASSES, 'truck': 'Car', 'bus': 'Car'},
    'rope3d': {**_BASE_CLASSES, 'truck': 'Bus', 'bus': 'Bus'},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dair_calibration(data_root, image_id):
    root = Path(data_root) / 'calib'
    filename = f'{image_id:06d}.json'
    camera = read_json(root / 'camera_intrinsic' / filename)
    extrinsics = read_json(root / 'virtuallidar_to_camera' / filename)
    transform = np.eye(4)
    if 'Tr_velo_to_cam' in extrinsics:
        transform[:3] = np.asarray(extrinsics['Tr_velo_to_cam']).reshape(3, 4)
    else:
        transform[:3, :3] = extrinsics['rotation']
        transform[:3, 3] = np.asarray(extrinsics['translation']).reshape(3)
    return np.asarray(camera['cam_K']).reshape(3, 3), transform


def rope_calibration(data_root, token):
    from ..data.preparation.rope3d import find_calibration, get_cam2lidar, load_calib

    calib_file, denorm_file = find_calibration(data_root, token)
    _, _, camera_to_lidar, _ = get_cam2lidar(denorm_file)
    return load_calib(calib_file), np.linalg.inv(camera_to_lidar)


def _corners_from_bottom(length, width, height, yaw, bottom):
    cos, sin = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    corners = np.array([
        [length / 2, length / 2, -length / 2, -length / 2] * 2,
        [width / 2, -width / 2, -width / 2, width / 2] * 2,
        [0, 0, 0, 0, height, height, height, height],
    ])
    return rotation @ corners + bottom[:, None]


def _observation_angle(length, width, height, yaw, bottom, rotation, translation):
    corners = _corners_from_bottom(length, width, height, yaw, bottom)
    camera_corners = rotation @ corners + translation[:, None]
    camera_center = rotation @ bottom + translation
    dx = camera_corners[0, 0] - camera_corners[0, 3]
    dz = camera_corners[2, 0] - camera_corners[2, 3]
    alpha = math.atan2(-dz, dx) - math.atan2(camera_center[0], camera_center[2])
    if alpha > math.pi:
        alpha -= 2 * math.pi
    if alpha <= -math.pi:
        alpha += 2 * math.pi
    alpha_arctan = np.arctan(np.tan(alpha))
    return alpha_arctan + math.pi if np.cos(alpha) < 0 else alpha_arctan


def _image_box(width, length, height, yaw, bottom, transform, projection):
    # Keep the width/length order and image bounds used for legacy AP.
    corners = _corners_from_bottom(width, length, height, yaw, bottom)
    homogeneous = np.concatenate((corners, np.ones((1, corners.shape[1]))), axis=0)
    image = projection @ (transform @ homogeneous)
    xs, ys = image[:2] / image[2]
    return max(min(xs), 0.0), max(min(ys), 0.0), min(max(xs), 1920.0), min(max(ys), 1080.0)


def kitti_rows(predictions, intrinsics, transform, dataset, score_threshold=0.45):
    """Serialize detections as KITTI rows, retaining the original strict score gate."""
    class_map = CLASS_MAP[dataset]
    rotation, translation = transform[:3, :3], transform[:3, 3]
    projection = np.concatenate((intrinsics, np.zeros((3, 1))), axis=1)
    for pred in predictions:
        score, name = pred['detection_score'], pred['detection_name']
        if not (score > score_threshold and name in class_map):
            continue
        width, length, height = pred['size']
        x, y, z = pred['translation']
        yaw = pred['box_yaw']
        bottom = np.array([x, y, z])
        alpha = _observation_angle(length, width, height, yaw, bottom, rotation, translation)
        # The old projection reconstructed z through the gravity center.
        image_bottom = np.array([x, y, (z + height / 2) - height / 2])
        box = _image_box(width, length, height, yaw, image_bottom, transform, projection)
        location = (transform @ np.array([x, y, z, 1]))[:3]
        # Preserve the archive's serialized dimension order (h, l, w).
        values = [alpha, *box, height, length, width, *location, 0.5 * np.pi - yaw, score]
        yield ' '.join([class_map[name], '0', '0', *(str(round(value, 4)) for value in values)])
