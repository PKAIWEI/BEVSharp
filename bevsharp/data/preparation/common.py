"""Read and write the single camera metadata used by the training loader."""

import json
import math
import pickle
import re
from pathlib import Path

import numpy as np


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_partitions(train_ids, val_ids):
    """Reject invalid or overlapping IDs while retaining the supplied order."""
    for split, sample_ids in (("train", train_ids), ("val", val_ids)):
        if not isinstance(sample_ids, list) or not sample_ids:
            raise ValueError(f"Expected a nonempty list of {split} sample IDs")
        for token in sample_ids:
            if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", token) or token in (".", ".."):
                raise ValueError(f"Invalid {split} sample ID: {token!r}")
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(f"Duplicate sample IDs in {split} split")
    if set(train_ids) & set(val_ids):
        raise ValueError("Train and validation splits overlap")


def frame_info(token, filename, rotation, translation, intrinsic, denorm, annotations, lidar_file=None):
    timestamp = 1000000
    ego_pose = dict(token=token, timestamp=timestamp, translation=[0.0, 0.0, 0.0],
                    rotation=[1.0, 0.0, 0.0, 0.0])
    sensor = dict(token=token, sensor_token=token, translation=translation,
                  rotation_matrix=rotation, camera_intrinsic=intrinsic)
    camera = dict(sample_token=token, timestamp=timestamp, is_key_frame=True,
                  height=1080, width=1920, filename=filename, ego_pose=ego_pose,
                  calibrated_sensor=sensor, denorm=denorm)
    lidar = {} if lidar_file is None else dict(
        sample_token=token, timestamp=timestamp, filename=lidar_file,
        ego_pose=ego_pose, calibrated_sensor=sensor)
    return dict(sample_token=token, timestamp=timestamp, scene_token=token,
                cam_infos={"CAM_FRONT": camera}, lidar_infos={"LIDAR_TOP": lidar},
                sweeps=[], ann_infos=annotations)


def annotation(token, category, position, dimensions, yaw, visibility=0):
    from pyquaternion import Quaternion

    rotation = Quaternion(matrix=np.array([
        [math.cos(yaw), -math.sin(yaw), 0],
        [math.sin(yaw), math.cos(yaw), 0],
        [0, 0, 1],
    ]))
    return dict(category_name=category, translation=position, rotation=rotation,
                size=dimensions, prev="", next="", sample_token=token,
                instance_token=token, token=token, visibility_token=str(visibility),
                num_lidar_pts=3, num_radar_pts=0, velocity=np.zeros(3))


def write_infos(path, infos):
    with Path(path).open("wb") as handle:
        pickle.dump(infos, handle, protocol=pickle.HIGHEST_PROTOCOL)
