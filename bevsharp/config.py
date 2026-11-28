# Contains detector configuration adapted from BEVHeight.
"""Shared A3 settings and the dataset/backbone options in each YAML preset."""
from dataclasses import dataclass
from pathlib import Path

import yaml


IMAGE_SIZE = (864, 1536)
IMAGE_NORMALIZATION = dict(
    img_mean=[123.675, 116.28, 103.53], img_std=[58.395, 57.12, 57.375],
    to_rgb=True,
)
IMAGE_AUGMENTATION = dict(
    final_dim=IMAGE_SIZE, H=1080, W=1920, bot_pct_lim=(0.0, 0.0),
    cams=['CAM_FRONT'], Ncams=1,
)
CLASS_NAMES = (
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone',
)
DETECTION_TASKS = (
    ('car',), ('truck', 'construction_vehicle'), ('bus', 'trailer'),
    ('barrier',), ('motorcycle', 'bicycle'), ('pedestrian', 'traffic_cone'),
)
INFO_PREFIXES = {'dair': 'dair_12hz_infos', 'rope3d': 'rope3d_12hz_infos_hom'}


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str
    backbone_depth: int
    bev_cell_size: float
    height_bound: tuple[float, float, int]
    activation_checkpointing: bool = False
    offset_channels: int = 64
    offset_loss_weight: float = 0.01
    lr_at_batch64: float = 2e-4
    weight_decay: float = 1e-7
    lr_milestones: tuple[int, ...] = (19, 23)
    lr_decay: float = 0.1
    gradient_clip_norm: float = 5.0
    checkpoint_interval: int = 5

    def info_path(self, info_dir: Path, split: str) -> Path:
        return info_dir / f'{INFO_PREFIXES[self.dataset]}_{split}.pkl'

    def learning_rate(self, global_batch: int) -> float:
        return self.lr_at_batch64 / 64 * global_batch

    def model_settings(self, *, pretrained: bool) -> tuple[dict, dict]:
        cell = self.bev_cell_size
        x_bound = [0, 140.8, cell]
        y_bound = [-70.4, 70.4, cell]
        z_bound = [-5, 3, 8]
        range_xyz = [x_bound[0], y_bound[0], z_bound[0],
                     x_bound[1], y_bound[1], z_bound[1]]
        post_range = [0.0, -70.4, -10.0, 140.8, 70.4, 10.0]
        output_stride = 4
        # The CenterPoint coder uses its own voxel size before output stride.
        head_voxel = [cell / output_stride, cell / output_stride, z_bound[2]]
        head_grid = [round((hi - lo) / step)
                     for lo, hi, step in zip(range_xyz[:3], range_xyz[3:], head_voxel)]
        image_backbone = dict(
            type='ResNet', depth=self.backbone_depth, frozen_stages=0,
            norm_eval=False, out_indices=[0, 1, 2, 3],
        )
        if pretrained:
            image_backbone['init_cfg'] = dict(
                type='Pretrained', checkpoint=f'torchvision://resnet{self.backbone_depth}')
        backbone = dict(
            x_bound=x_bound, y_bound=y_bound, z_bound=z_bound,
            d_bound=list(self.height_bound), final_dim=IMAGE_SIZE,
            output_channels=80, downsample_factor=16, offset_channels=self.offset_channels,
            img_backbone_conf=image_backbone,
            img_neck_conf=dict(
                type='SECONDFPN', in_channels=[256, 512, 1024, 2048],
                upsample_strides=[0.25, 0.5, 1, 2], out_channels=[128] * 4,
            ),
            height_net_conf=dict(in_channels=512, mid_channels=512),
        )
        head = dict(
            bev_backbone_conf=dict(
                type='ResNet', in_channels=80, depth=18, num_stages=3,
                strides=(1, 2, 2), dilations=(1, 1, 1), out_indices=[0, 1, 2],
                norm_eval=False, base_channels=160,
            ),
            bev_neck_conf=dict(
                type='SECONDFPN', in_channels=[80, 160, 320, 640],
                upsample_strides=[1, 2, 4, 8], out_channels=[64] * 4,
            ),
            tasks=[dict(num_class=len(task), class_names=list(task))
                   for task in DETECTION_TASKS],
            common_heads=dict(reg=(2, 2), height=(1, 2), dim=(3, 2),
                              rot=(2, 2), vel=(2, 2)),
            bbox_coder=dict(
                type='CenterPointBBoxCoder', post_center_range=post_range,
                max_num=500, score_threshold=0.1, out_size_factor=output_stride,
                voxel_size=head_voxel, pc_range=range_xyz, code_size=9,
            ),
            train_cfg=dict(
                point_cloud_range=range_xyz, grid_size=head_grid, voxel_size=head_voxel,
                out_size_factor=output_stride, dense_reg=1, gaussian_overlap=0.1,
                max_objs=500, min_radius=2, code_weights=[1.0] * 8 + [0.5] * 2,
            ),
            test_cfg=dict(
                post_center_limit_range=post_range, max_per_img=500, max_pool_nms=False,
                min_radius=[4, 12, 10, 1, 0.85, 0.175], score_threshold=0.1,
                out_size_factor=output_stride, voxel_size=head_voxel, nms_type='circle',
                pre_max_size=1000, post_max_size=83, nms_thr=0.2,
            ),
            in_channels=256, loss_cls=dict(type='GaussianFocalLoss', reduction='mean'),
            loss_bbox=dict(type='L1Loss', reduction='mean', loss_weight=0.25),
            gaussian_overlap=0.1, min_radius=2,
        )
        return backbone, head


def load_config(path: Path) -> ExperimentConfig:
    with path.open(encoding='utf-8') as handle:
        try:
            values = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ValueError(f'Malformed YAML: {exc}') from exc
    if not isinstance(values, dict):
        raise ValueError('The config should be a mapping of setting names to values')
    config = ExperimentConfig(**values)
    if config.dataset not in INFO_PREFIXES:
        raise ValueError('Dataset must be dair or rope3d')
    if config.backbone_depth not in (50, 101) or config.bev_cell_size not in (0.4, 0.8):
        raise ValueError('Choose backbone depth 50 or 101 and a grid size of 0.4 or 0.8 m')
    low, high, count = config.height_bound
    if not low < high or type(count) is not int or count < 3:
        raise ValueError('height_bound must be [min_height, max_height, candidate_count]')
    return config
