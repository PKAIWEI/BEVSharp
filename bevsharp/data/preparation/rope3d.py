"""Prepare the fixed Rope3D split used for the A3 reference run.

Camera transforms and label conventions follow BEVHeight's Rope3D scripts.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .common import annotation, frame_info, validate_partitions, write_infos


_TRAIN_CLASSES = {
    "car": "vehicle.car", "van": "vehicle.car", "truck": "vehicle.truck",
    "bus": "vehicle.bus.rigid", "cyclist": "vehicle.bicycle",
    "tricyclist": "vehicle.trailer", "motorcyclist": "vehicle.motorcycle",
    "pedestrian": "human.pedestrian.adult", "trafficcone": "movable_object.trafficcone",
}
_EVAL_CLASSES = {
    "car": "Car", "van": "Car", "truck": "Bus", "bus": "Bus",
    "pedestrian": "Pedestrian", "cyclist": "Cyclist", "motorcyclist": "Cyclist",
    "tricyclist": "Cyclist",
}


def load_calib(calib_file):
    """Read the camera intrinsic matrix from the Rope3D P2 row."""
    for line in Path(calib_file).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields and fields[0] == "P2:":
            return np.array(fields[1:], dtype=np.float32).reshape(3, 4)[:, :3]
    raise ValueError(f"Missing P2 calibration: {calib_file}")


def get_cam2lidar(denorm_file):
    """Return camera to ground reference rotation, translation, matrix and plane."""
    plane = Path(denorm_file).read_text(encoding="utf-8").splitlines()[0]
    denorm = np.array(plane.split(), dtype=float).reshape(4)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    rz = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    origin = np.array([0, 1, 0])
    target = -denorm[:3]
    norm = np.sqrt(target[0] ** 2 + target[1] ** 2 + target[2] ** 2)
    if not np.isfinite(denorm).all() or norm == 0:
        raise ValueError(f"Invalid road plane: {denorm_file}")
    target = target / norm
    angle = math.acos(np.clip(np.inner(target, origin), -1.0, 1.0))
    axis = np.cross(target, origin)
    axis_norm = np.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
    # A parallel normal does not define an axis. For a level plane angle is zero.
    axis = axis / axis_norm if axis_norm else np.array([1.0, 0.0, 0.0])
    rotated, _ = cv2.Rodrigues(axis.astype(np.float32) * angle)
    rotation = rz @ (rx @ rotated.astype(np.float32))

    height = abs(denorm[3]) / np.sqrt(np.sum(np.square(denorm[:3])))
    translation = [0, 0, height]
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return rotation, translation, transform, denorm


def find_calibration(data_root, token):
    """Find original calibration and road plane files for a frame token."""
    data_root = Path(data_root)
    name = f"{token}.txt"
    for source in (data_root, data_root / "training", data_root / "validation"):
        denorm = source / "denorm" / name
        if denorm.is_file():
            calib = source / "calib" / name
            if not calib.is_file():
                raise FileNotFoundError(calib)
            return calib, denorm
    raise FileNotFoundError(data_root / "denorm" / name)


def _label_fields(path):
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 15:
            raise ValueError(f"Expected a KITTI label in {path}:{i}")
        yield fields


def _position_and_angles(row):
    position = np.array(row[11:14], dtype=np.float32)
    alpha = float(row[3])
    ry = float(row[14])
    if alpha > np.pi:
        alpha -= 2 * np.pi
        ry = alpha + np.arctan2(position[0], position[2])
        if ry > np.pi:
            ry -= 2 * np.pi
        if ry < -np.pi:
            ry += 2 * np.pi
    return position, alpha, ry


def _training_annotation(token, row, cam_to_lidar):
    category = _TRAIN_CLASSES.get(row[0])
    if category is None:
        return None
    height, width, length = map(float, row[8:11])
    dimensions = [length, width, height]
    if sum(dimensions) == 0:
        return None
    _, _, ry = _position_and_angles(row)
    if ry > 2 * np.pi:
        ry -= 2 * np.pi
    if ry < -2 * np.pi:
        ry += 2 * np.pi
    yaw = 0.5 * np.pi - ry
    position = np.array([*map(float, row[11:14]), 1.0]).reshape(4, 1)
    center = (cam_to_lidar @ position).squeeze(-1)[:3]
    center[2] += 0.5 * height
    return annotation(token, category, center, dimensions, yaw, int(row[2]))


def _kitti_label(row):
    category = _EVAL_CLASSES.get(row[0])
    if category is None:
        return None
    position, alpha, ry = _position_and_angles(row)
    if np.sum(position) < 10e-9:
        return None
    row = row.copy()
    row[0] = category
    truncated = int(row[1])
    row[1] = str(0.0 if truncated > 0 else truncated)
    row[3] = str(alpha)
    row[14] = str(ry)
    return " ".join(row) + "\n"


def prepare(data_root, output_dir, split_dir=None):
    data_root, output_dir = Path(data_root), Path(output_dir)
    split_dir = data_root / "ImageSets" if split_dir is None else Path(split_dir)
    train_ids, val_ids = [
        [line.strip() for line in (split_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines()
         if line.strip()]
        for split in ("train", "val")
    ]
    validate_partitions(train_ids, val_ids)
    token_map = {token: f"{index:06d}" for index, token in enumerate(train_ids + val_ids)}
    gt_dir = output_dir / "kitti" / "training" / "label_2"
    gt_dir.mkdir(parents=True, exist_ok=True)

    for split, sample_ids in (("train", train_ids), ("val", val_ids)):
        infos = []
        for token in tqdm(sample_ids, desc=f"Rope3D {split}"):
            filename = f"image_2/{token}.jpg"
            if not (data_root / filename).is_file():
                raise FileNotFoundError(data_root / filename)
            calib, plane = find_calibration(data_root, token)
            intrinsic = load_calib(calib)
            rotation, translation, transform, denorm = get_cam2lidar(plane)
            labels = list(_label_fields(data_root / "label_2" / f"{token}.txt"))
            annotations = (_training_annotation(token, row, transform) for row in labels)
            infos.append(frame_info(token, filename, rotation, translation, intrinsic, denorm,
                                    [anno for anno in annotations if anno is not None]))
            if split == "val":
                labels = (_kitti_label(row) for row in labels)
                (gt_dir / f"{token_map[token]}.txt").write_text(
                    "".join(label for label in labels if label is not None), encoding="utf-8")
        write_infos(output_dir / f"rope3d_12hz_infos_hom_{split}.pkl", infos)
    (output_dir / "map_token2id.json").write_text(json.dumps(token_map) + "\n", encoding="utf-8")
    return len(train_ids), len(val_ids)
