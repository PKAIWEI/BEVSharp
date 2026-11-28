"""DAIR-V2X-I and Rope3D evaluation for monocular roadside detections.

Adapted from BEVHeight and the nuScenes devkit:
https://github.com/nutonomy/nuscenes-devkit/blob/57889ff20678577025326cfc24e57424a829be0a/python-sdk/nuscenes/eval/detection/evaluate.py
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .projection import dair_calibration, kitti_rows, read_json, rope_calibration


_DEFAULT_ATTRIBUTES = {
    'car': 'vehicle.parked',
    'pedestrian': 'pedestrian.moving',
    'trailer': 'vehicle.parked',
    'truck': 'vehicle.parked',
    'bus': 'vehicle.moving',
    'motorcycle': 'cycle.without_rider',
    'construction_vehicle': 'vehicle.parked',
    'bicycle': 'cycle.without_rider',
    'barrier': '',
    'traffic_cone': '',
}
_EVAL_CLASSES = {'dair': ('Car', 'Pedestrian', 'Cyclist'), 'rope3d': ('Car', 'Bus')}
_MODALITY = dict(use_lidar=False, use_camera=True, use_radar=False,
                 use_map=False, use_external=False)
_DAIR_TOKEN = re.compile(r'image/([0-9]{6})\.jpg')


def _attribute(name, velocity):
    if np.sqrt(velocity[0] ** 2 + velocity[1] ** 2) > 0.2:
        if name in ('car', 'construction_vehicle', 'bus', 'truck', 'trailer'):
            return 'vehicle.moving'
        if name in ('bicycle', 'motorcycle'):
            return 'cycle.with_rider'
    else:
        if name == 'pedestrian':
            return 'pedestrian.standing'
        if name == 'bus':
            return 'vehicle.stopped'
    return _DEFAULT_ATTRIBUTES[name]


def _write_json(path, value, **kwargs):
    path.write_text(json.dumps(value, **kwargs) + '\n', encoding='utf-8')


class RoadsideEvaluator:
    """Convert detector outputs and compute KITTI R40 scores on a validation split."""

    def __init__(self, class_names, *, dataset, data_root, gt_label_dir, token_map=None):
        if dataset not in _EVAL_CLASSES:
            raise ValueError(f'Unknown evaluation dataset: {dataset!r}')
        self.class_names = tuple(class_names)
        self.dataset = dataset
        self.data_root = Path(data_root)
        self.gt_label_dir = Path(gt_label_dir)
        self.token_map = Path(token_map) if token_map else self.data_root / 'map_token2id.json'

    def _format_predictions(self, results, img_metas):
        from nuscenes.utils.data_classes import Box
        from pyquaternion import Quaternion

        if len(results) != len(img_metas):
            raise ValueError('Prediction and metadata counts differ')
        annotations = {}
        for (boxes, scores, labels), metadata in zip(results, img_metas):
            token = metadata['token']
            if token in annotations:
                raise ValueError(f'Duplicate prediction for validation token: {token}')
            translation = np.asarray(metadata['ego2global_translation'])
            rotation = Quaternion(metadata['ego2global_rotation'])
            frame = []
            for box, score, label in zip(boxes, scores, labels, strict=True):
                name = self.class_names[int(label)]
                yaw = float(box[6])
                quat = Quaternion(axis=[0, 0, 1], radians=yaw)
                velocity = [*box[7:].tolist(), 0]
                transformed = Box(box[:3], box[[4, 3, 5]], quat, velocity=velocity)
                transformed.rotate(rotation)
                transformed.translate(translation)
                frame.append(dict(
                    sample_token=token,
                    translation=transformed.center.tolist(),
                    size=transformed.wlh.tolist(),
                    rotation=transformed.orientation.elements.tolist(),
                    box_yaw=yaw,
                    velocity=np.asarray(transformed.velocity[:2]).tolist(),
                    detection_name=name,
                    detection_score=float(score),
                    attribute_name=_attribute(name, transformed.velocity),
                ))
            annotations[token] = frame
        return annotations

    def _image_ids(self, tokens):
        if self.dataset == 'dair':
            image_ids = {}
            for token in tokens:
                match = _DAIR_TOKEN.fullmatch(token)
                if match is None:
                    raise ValueError(f'Expected a DAIR token such as image/000000.jpg, got {token!r}')
                image_ids[token] = int(match[1])
        else:
            token_map = read_json(self.token_map)
            bad = [token for token in tokens if Path(token).name != token or token not in token_map]
            if bad:
                raise ValueError(f'Invalid or unmapped Rope3D validation tokens: {bad[:10]}')
            image_ids = {token: int(token_map[token]) for token in tokens}
        if len(set(image_ids.values())) != len(image_ids):
            raise ValueError('Multiple validation frames map to the same numeric KITTI ID')
        return image_ids

    def evaluate(self, results, img_metas, output_dir, *, expected_tokens=None):
        """Write results and return mean loose Moderate 3D AP for the dataset classes."""
        predictions = self._format_predictions(results, img_metas)
        tokens = list(predictions if expected_tokens is None else expected_tokens)
        if not tokens:
            raise ValueError('Evaluation requires a nonempty validation set')
        if len(tokens) != len(set(tokens)):
            raise ValueError('Validation split contains duplicate tokens')
        missing = sorted(set(tokens) - predictions.keys())
        extra = sorted(predictions.keys() - set(tokens))
        if missing or extra:
            raise ValueError(f'Prediction tokens differ from validation split: missing={missing[:10]}, '
                             f'extra={extra[:10]}')
        ids = self._image_ids(tokens)

        output_dir = Path(output_dir)
        prediction_dir = output_dir / 'kitti' / 'data'
        prediction_dir.mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / 'results_nusc.json', {'meta': _MODALITY, 'results': predictions})
        for token in tokens:
            image_id = ids[token]
            if self.dataset == 'dair':
                intrinsics, transform = dair_calibration(self.data_root, image_id)
            else:
                intrinsics, transform = rope_calibration(self.data_root, token)
            filename = prediction_dir / f'{image_id:06d}.txt'
            contents = ''.join(row + '\n' for row in kitti_rows(
                predictions[token], intrinsics, transform, self.dataset))
            filename.write_text(contents, encoding='utf-8')

        # DAIR uses official split order. Rope3D uses the converted numeric ID order.
        image_ids = list(ids.values())
        if self.dataset == 'rope3d' or expected_tokens is None:
            image_ids.sort()
        return self._score(prediction_dir, output_dir / 'metrics' / 'R40', image_ids)

    def _score(self, prediction_dir, metric_dir, image_ids):
        from .kitti.labels import get_label_annos
        from .kitti.metrics import kitti_eval

        classes = _EVAL_CLASSES[self.dataset]
        pred_annos = get_label_annos(prediction_dir, image_ids)
        gt_annos = get_label_annos(self.gt_label_dir, image_ids)
        summary, values = kitti_eval(gt_annos, pred_annos, classes,
                                     eval_types=['bbox', 'bev', '3d'], metric='R40')
        primary = sum(float(values[f'KITTI/{name}_3D_moderate_loose']) for name in classes) / len(classes)
        metric_dir.mkdir(parents=True, exist_ok=True)
        (metric_dir / 'summary.txt').write_text(summary, encoding='utf-8')
        image_bytes = ''.join(f'{image_id:06d}\n' for image_id in image_ids).encode()
        _write_json(metric_dir / 'metrics.json', {
            'primary_ap3d_moderate_loose_mean': primary,
            'sample_count': len(image_ids),
            'image_ids_sha256': hashlib.sha256(image_bytes).hexdigest(),
            'metrics': {key: float(value) for key, value in values.items()},
        }, indent=2, sort_keys=True)
        print(summary)
        return primary
