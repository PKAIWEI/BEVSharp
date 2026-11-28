# Copyright (c) Megvii Inc. All rights reserved.
# Portions adapted from Lift, Splat, Shoot (Jonah Philion and Sanja Fidler).
# Copyright (C) 2020 NVIDIA Corporation. All rights reserved.
# See licenses/Lift-Splat-Shoot.txt.
"""Camera geometry and the A3 image-to-BEV transform."""

import numpy as np
import torch
from mmdet.models import build_backbone
from mmdet3d.models import build_neck
from torch import nn

from .height_network import HeightNet
from .pooling import bilinear_pooling
from .refinement import OffsetRefinement, geometry_sensitivity


class HeightViewTransform(nn.Module):
    """Lift image context with A3 height refinement and scatter to BEV.

    Projection is adapted from BEVHeight and Lift-Splat-Shoot.
    """

    def __init__(self, x_bound, y_bound, z_bound, d_bound, final_dim,
                 downsample_factor, output_channels, img_backbone_conf,
                 img_neck_conf, height_net_conf, offset_channels=64):
        super().__init__()
        self.downsample_factor = downsample_factor
        self.d_bound = d_bound
        self.final_dim = final_dim
        self.output_channels = output_channels

        self.register_buffer(
            'voxel_size',
            torch.Tensor([row[2] for row in [x_bound, y_bound, z_bound]]))
        self.register_buffer(
            'voxel_coord',
            torch.Tensor([
                row[0] + row[2] / 2.0 for row in [x_bound, y_bound, z_bound]
            ]))
        self.register_buffer(
            'voxel_num',
            torch.LongTensor([(row[1] - row[0]) / row[2]
                              for row in [x_bound, y_bound, z_bound]]))
        self.register_buffer('frustum', self.create_frustum())
        self.height_channels, _, _, _ = self.frustum.shape

        self.img_backbone = build_backbone(img_backbone_conf)
        self.img_neck = build_neck(img_neck_conf)
        self.height_net = self._configure_height_net(height_net_conf)
        # Preserve the archived initialization without advancing the model RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261112)
            self.refiner = OffsetRefinement(
                self.output_channels, self.frustum[:, 0, 0, 2], offset_channels)

        self.img_neck.init_weights()
        self.img_backbone.init_weights()

    def _configure_height_net(self, height_net_conf):
        return HeightNet(
            height_net_conf['in_channels'],
            height_net_conf['mid_channels'],
            self.output_channels,
            self.height_channels,
        )

    def create_frustum(self):
        """Generate frustum"""
        # make grid in image plane
        ogfH, ogfW = self.final_dim
        fH, fW = ogfH // self.downsample_factor, ogfW // self.downsample_factor

        # DID
        alpha = 1.5
        d_coords = np.arange(self.d_bound[2]) / self.d_bound[2]
        d_coords = np.power(d_coords, alpha)
        d_coords = self.d_bound[0] + d_coords * (self.d_bound[1] - self.d_bound[0])
        d_coords = torch.tensor(d_coords, dtype=torch.float).view(-1, 1, 1).expand(-1, fH, fW)

        D, _, _ = d_coords.shape
        x_coords = torch.linspace(0, ogfW - 1, fW, dtype=torch.float).view(
            1, 1, fW).expand(D, fH, fW)
        y_coords = torch.linspace(0, ogfH - 1, fH,
                                  dtype=torch.float).view(1, fH,
                                                          1).expand(D, fH, fW)
        paddings = torch.ones_like(d_coords)

        # D x H x W x 3
        frustum = torch.stack((x_coords, y_coords, d_coords, paddings), -1)
        return frustum

    def height_to_location(self, points, sensor2ego_mat, sensor2virtual_mat, intrin_mat, reference_heights,
                        height_offsets=None, return_ray_valid=False):
        batch_size, num_cams, _, _ = sensor2ego_mat.shape
        reference_heights = reference_heights.view(batch_size, num_cams, 1, 1, 1, 1,
                                                   1).repeat(1, 1, points.shape[2], points.shape[3], points.shape[4], 1, 1)
        height = -1 * points[:, :, :, :, :, 2, :] + reference_heights[:, :, :, :, :, 0, :]
        if height_offsets is not None:
            height = height - height_offsets.unsqueeze(-1)

        points_const = points.clone()
        points_const[:, :, :, :, :, 2, :] = 10
        points_const = torch.cat(
            (points_const[:, :, :, :, :, :2] * points_const[:, :, :, :, :, 2:3],
             points_const[:, :, :, :, :, 2:]), 5)
        combine_virtual = sensor2virtual_mat.matmul(torch.inverse(intrin_mat))
        points_virtual = combine_virtual.view(batch_size, num_cams, 1, 1, 1, 4, 4).matmul(points_const)
        denominator = points_virtual[:, :, :, :, :, 1, 0]
        if return_ray_valid:
            ray_valid = torch.isfinite(denominator) & (denominator.abs() > 1e-6)
            denominator = torch.where(ray_valid, denominator, torch.ones_like(denominator))
        ratio = height[:, :, :, :, :, 0] / denominator
        ratio = ratio.view(batch_size, num_cams, ratio.shape[2], ratio.shape[3], ratio.shape[4], 1, 1).repeat(1, 1, 1, 1, 1, 4, 1)
        points = points_virtual * ratio
        points[:, :, :, :, :, 3, :] = 1
        combine_ego = sensor2ego_mat.matmul(torch.inverse(sensor2virtual_mat))
        points = combine_ego.view(batch_size, num_cams, 1, 1, 1, 4,
                              4).matmul(points)
        if return_ray_valid:
            return points, ray_valid
        return points

    def get_geometry(self, sensor2ego_mat, sensor2virtual_mat, intrin_mat, ida_mat, reference_heights, bda_mat,
                     height_offsets=None, return_ray_valid=False):
        """Transfer points from camera coord to ego coord.

        Args:
            rots(Tensor): Rotation matrix from camera to ego.
            trans(Tensor): Translation matrix from camera to ego.
            intrins(Tensor): Intrinsic matrix.
            post_rots_ida(Tensor): Rotation matrix for ida.
            post_trans_ida(Tensor): Translation matrix for ida
            post_rot_bda(Tensor): Rotation matrix for bda.

        Returns:
            Tensors: points ego coord.
        """
        batch_size, num_cams, _, _ = sensor2ego_mat.shape

        # undo post-transformation
        # B x N x D x H x W x 3
        points = self.frustum
        ida_mat = ida_mat.view(batch_size, num_cams, 1, 1, 1, 4, 4)
        points = ida_mat.inverse().matmul(points.unsqueeze(-1))
        location = self.height_to_location(
            points, sensor2ego_mat, sensor2virtual_mat, intrin_mat,
            reference_heights, height_offsets, return_ray_valid)
        if return_ray_valid:
            points, ray_valid = location
        else:
            points = location
        if bda_mat is not None:
            bda_mat = bda_mat.unsqueeze(1).repeat(1, num_cams, 1, 1).view(
                batch_size, num_cams, 1, 1, 1, 4, 4)
            points = (bda_mat @ points).squeeze(-1)
        else:
            points = points.squeeze(-1)
        if return_ray_valid:
            return points[..., :3], ray_valid
        return points[..., :3]

    def get_cam_feats(self, imgs):
        """Get feature maps from images."""
        batch_size, num_sweeps, num_cams, num_channels, imH, imW = imgs.shape

        imgs = imgs.flatten().view(batch_size * num_sweeps * num_cams,
                                   num_channels, imH, imW)
        img_feats = self.img_neck(self.img_backbone(imgs))[0]
        img_feats = img_feats.reshape(batch_size, num_sweeps, num_cams,
                                      img_feats.shape[1], img_feats.shape[2],
                                      img_feats.shape[3])
        return img_feats

    def forward(self, sweep_imgs, mats_dict, *, return_aux=False):
        """Project the current frame, with tensors shaped [B, 1, Cam, ...]."""
        batch, sweeps, cams, _, _, _ = sweep_imgs.shape
        if sweeps != 1:
            raise ValueError('BEVSharp uses one image sweep per sample')
        img_feats = self.get_cam_feats(sweep_imgs)[:, 0]
        height_feature = self.height_net(img_feats.flatten(0, 1), mats_dict)
        probability = height_feature[:, :self.height_channels].softmax(1)
        context = height_feature[:, self.height_channels:(
            self.height_channels + self.output_channels)]

        sensor2ego = mats_dict['sensor2ego_mats'][:, 0]
        sensor2virtual = mats_dict['sensor2virtual_mats'][:, 0]
        intrinsics = mats_dict['intrin_mats'][:, 0]
        ida = mats_dict['ida_mats'][:, 0]
        bda = mats_dict.get('bda_mat')
        sensitivity, valid_ray = geometry_sensitivity(
            self.frustum, sensor2ego, sensor2virtual, intrinsics, ida, bda,
            self.voxel_size)
        offset, offset_loss, _, stats = self.refiner(
            context, probability, sensitivity, valid_ray)
        height_offsets = offset.reshape(batch, cams, self.height_channels,
                                        *context.shape[-2:])
        lifted = probability.unsqueeze(1) * context.unsqueeze(2)
        lifted = lifted.reshape(batch, cams, *lifted.shape[1:])
        geom_xyz, ray_valid = self.get_geometry(
            sensor2ego, sensor2virtual, intrinsics, ida,
            mats_dict['reference_heights'][:, 0], bda,
            height_offsets=height_offsets, return_ray_valid=True)
        lifted = lifted.permute(0, 1, 3, 4, 5, 2)
        pooled = bilinear_pooling(
            geom_xyz.float(), lifted.float().contiguous(), self.voxel_size,
            self.voxel_coord, self.voxel_num, ray_valid=ray_valid,
            return_stats=return_aux)
        if return_aux:
            feature_map, pool_stats = pooled
            return feature_map.contiguous(), {
                'offset_loss': offset_loss, **stats, **pool_stats,
            }
        return pooled.contiguous()
