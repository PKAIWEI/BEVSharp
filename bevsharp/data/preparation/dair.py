"""Build DAIR-V2X-I infos and validation labels for the R40 evaluator.

Adapted from BEVHeight's gen_info_dair and DAIR-V2X's KITTI conversion.
"""

import math
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .common import annotation, frame_info, read_json, validate_partitions, write_infos


_TRAIN_CLASSES = {
    "car": "vehicle.car", "van": "vehicle.car", "truck": "vehicle.truck",
    "bus": "vehicle.bus.rigid", "cyclist": "vehicle.bicycle", "bicycle": "vehicle.bicycle",
    "tricyclist": "vehicle.bicycle", "motorcycle": "vehicle.bicycle",
    "motorcyclist": "vehicle.bicycle", "barrowlist": "vehicle.bicycle",
    "barrow": "vehicle.bicycle", "pedestrian": "human.pedestrian.adult",
    "traffic_cone": "movable_object.trafficcone",
}
_EVAL_CLASSES = {"Truck": "Car", "Van": "Car", "Bus": "Car", "Tricyclist": "Cyclist",
                 "Motorcyclist": "Cyclist", "Barrowlist": "Cyclist"}


def _box(label):
    location = label["3d_location"]
    dimensions = label["3d_dimensions"]
    x, y, z = (float(location[key]) for key in ("x", "y", "z"))
    length, width, height = (float(dimensions[key]) for key in ("l", "w", "h"))
    return x, y, z, length, width, height, float(label["rotation"])


def _load_calibration(data_root, sample_id):
    calib_dir = data_root / "calib"
    intrinsic = np.array(read_json(calib_dir / "camera_intrinsic" / f"{sample_id}.json")["cam_K"]).reshape(3, 3)
    extrinsic = read_json(calib_dir / "virtuallidar_to_camera" / f"{sample_id}.json")
    rotation = np.array(extrinsic["rotation"]).reshape(3, 3)
    translation = np.array(extrinsic["translation"]).reshape(3, 1)
    return intrinsic, rotation, translation


def _reference_geometry(rotation, translation):
    lidar_to_camera = np.eye(4)
    lidar_to_camera[:3, :3] = rotation
    lidar_to_camera[:3, 3] = translation.ravel()
    camera_to_lidar = np.linalg.inv(lidar_to_camera)

    points = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
    p1, p2, p3 = (lidar_to_camera @ points.T).T[:, :3]
    normal = np.cross(p2 - p1, p3 - p1)
    denorm = -np.array([*normal, -np.dot(normal, p1)])
    return camera_to_lidar[:3, :3], camera_to_lidar[:3, 3].copy(), denorm


def _kitti_label(label, rotation, translation):
    x, y, z, length, width, height, lidar_yaw = _box(label)
    # The reference KITTI filter checks column 9, which contains the width.
    if not width > 0:
        return None
    bottom = np.array([x, y, z - height / 2])
    center_cam = (rotation @ bottom[:, None] + translation).ravel()
    r_box = np.array([[math.cos(lidar_yaw), -math.sin(lidar_yaw), 0],
                      [math.sin(lidar_yaw), math.cos(lidar_yaw), 0], [0, 0, 1]])
    corners = np.array([[length / 2, -length / 2], [width / 2, width / 2], [0, 0]])
    corners_cam = rotation @ (r_box @ corners + bottom[:, None]) + translation
    dx, _, dz = corners_cam[:, 0] - corners_cam[:, 1]
    yaw = math.atan2(-dz, dx)
    alpha = yaw - math.atan2(center_cam[0], center_cam[2])
    if alpha > math.pi:
        alpha -= 2 * math.pi
    if alpha <= -math.pi:
        alpha += 2 * math.pi
    alpha_arctan = np.arctan(np.tan(alpha))
    if np.cos(alpha) < 0:
        alpha_arctan += math.pi

    box2d = label["2d_box"]
    category = str(label["type"]).title()
    # Keep the DAIR conversion's lidar yaw convention in the written label.
    kitti_yaw = -0.5 * np.pi - lidar_yaw
    kitti_center = np.hstack((rotation, translation)) @ np.array([*bottom, 1.0])
    fields = (_EVAL_CLASSES.get(category, category), label["truncated_state"],
              label["occluded_state"], alpha_arctan,
              *(box2d[key] for key in ("xmin", "ymin", "xmax", "ymax")),
              height, width, length, *kitti_center, kitti_yaw)
    return " ".join(map(str, fields)) + "\n"


def prepare(data_root, output_dir, split_file):
    data_root, output_dir = Path(data_root), Path(output_dir)
    split = read_json(split_file)
    train_ids, val_ids = split["train"], split["val"]
    validate_partitions(train_ids, val_ids)
    if any(len(token) != 6 or not token.isdigit() for token in train_ids + val_ids):
        raise ValueError("The DAIR split must contain six digit IDs such as '000284'")
    gt_dir = output_dir / "kitti" / "training" / "label_2"
    gt_dir.mkdir(parents=True, exist_ok=True)

    for name, sample_ids in (("train", train_ids), ("val", val_ids)):
        infos = []
        for sample_id in tqdm(sample_ids, desc=f"DAIR {name}"):
            token = f"image/{sample_id}.jpg"
            if not (data_root / token).is_file():
                raise FileNotFoundError(data_root / token)
            labels = read_json(data_root / "label" / "camera" / f"{sample_id}.json")
            intrinsic, rotation, translation = _load_calibration(data_root, sample_id)
            cam_rotation, cam_translation, denorm = _reference_geometry(rotation, translation)
            annotations = []
            for label in labels:
                category = _TRAIN_CLASSES.get(label["type"].lower())
                if category is not None:
                    x, y, z, length, width, height, yaw = _box(label)
                    anno = annotation(token, category, np.array([x, y, z]),
                                      np.array([length, width, height]), yaw)
                    anno["yaw_lidar"] = yaw
                    annotations.append(anno)
            infos.append(frame_info(token, token, cam_rotation, cam_translation, intrinsic,
                                    denorm, annotations, f"velodyne/{sample_id}.pcd"))
            if name == "val":
                rows = (_kitti_label(label, rotation, translation) for label in labels)
                (gt_dir / f"{sample_id}.txt").write_text("".join(row for row in rows if row is not None),
                                                        encoding="utf-8")
        write_infos(output_dir / f"dair_12hz_infos_{name}.pkl", infos)
    return len(train_ids), len(val_ids)
