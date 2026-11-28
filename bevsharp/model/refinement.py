"""Bounded candidate-height refinement and analytic BEV sensitivity."""
import torch
from torch import nn


def candidate_radii(levels):
    """Half the smaller adjacent spacing; endpoints remain fixed."""
    radius = torch.zeros_like(levels)
    if levels.numel() > 2:
        left = levels[1:-1] - levels[:-2]
        right = levels[2:] - levels[1:-1]
        if not torch.all(left > 0) or not torch.all(right > 0):
            raise ValueError("Height candidates must be strictly increasing")
        radius[1:-1] = 0.5 * torch.minimum(left, right)
    return radius


def geometry_sensitivity(frustum, sensor2ego, sensor2virtual, intrin, ida,
                         bda, voxel_size, denominator_epsilon=1e-6,
                         return_jacobian=False):
    """Return ||d(qx,qy)/dh|| [BEV cells/m] and valid rays.

    The implementation mirrors height_to_location: IDA inverse, virtual camera
    transform, divide by virtual Y, ego transform, then optional BDA.
    """
    batch, cams = sensor2ego.shape[:2]
    _, height, width = frustum.shape[:3]
    point = frustum[:1].view(1, 1, 1, height, width, 4, 1)
    ida_inv = torch.inverse(ida).view(batch, cams, 1, 1, 1, 4, 4)
    point = ida_inv @ point
    constant = point.clone()
    constant[..., 2, :] = 10
    constant = torch.cat(
        (constant[..., :2, :] * constant[..., 2:3, :],
         constant[..., 2:, :]), dim=-2)
    virtual_transform = sensor2virtual @ torch.inverse(intrin)
    direction = (virtual_transform.view(batch, cams, 1, 1, 1, 4, 4)
                 @ constant)[..., :3, 0]
    vertical = direction[..., 1]
    valid = torch.isfinite(direction).all(-1) & (
        vertical.abs() > denominator_epsilon)
    safe_vertical = torch.where(valid, vertical, torch.ones_like(vertical))
    unit = direction / safe_vertical.unsqueeze(-1)
    ego_transform = sensor2ego @ torch.inverse(sensor2virtual)
    if bda is not None:
        ego_transform = bda.unsqueeze(1) @ ego_transform
    rotation = ego_transform[..., :2, :3]
    slope_xy = -torch.einsum("bcij,bcdhwj->bcdhwi", rotation, unit)
    slope_q = slope_xy / voxel_size[:2]
    sensitivity = torch.linalg.vector_norm(slope_q, dim=-1).squeeze(2)
    valid = valid.squeeze(2)
    sensitivity = torch.where(valid, sensitivity,
                              torch.zeros_like(sensitivity))
    if return_jacobian:
        jacobian = torch.where(valid.unsqueeze(-1), slope_q.squeeze(2),
                               torch.zeros_like(slope_q.squeeze(2)))
        return sensitivity, valid, jacobian
    return sensitivity, valid


class OffsetRefinement(nn.Module):
    """Predict a bounded offset for each candidate from context, P and G."""

    def __init__(self, context_channels, levels, hidden_channels=64):
        super().__init__()
        depth = levels.numel()
        self.register_buffer("height_levels", levels.clone().detach())
        self.register_buffer("radii", candidate_radii(levels))
        self.net = nn.Sequential(
            nn.Conv2d(context_channels + 2 * depth, hidden_channels, 3,
                      padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, depth, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, context, probability, sensitivity, valid_ray):
        batch_cams, depth, height, width = probability.shape
        radius = self.radii.view(1, depth, 1, 1)
        geometry = torch.log1p(radius * sensitivity.reshape(
            batch_cams, 1, height, width))
        logits = self.net(torch.cat((context, probability, geometry), 1))
        normalized = torch.tanh(logits)
        offset = radius * normalized
        valid = valid_ray.reshape(batch_cams, 1, height, width)
        internal = radius > 0
        mask = (valid & internal).expand_as(normalized)
        regularizer = (normalized.square() * mask).sum() / mask.sum().clamp_min(1)
        with torch.no_grad():
            abs_norm = normalized.abs()
            count = mask.sum().clamp_min(1)
            stats = {
                "mean_abs_normalized_offset": (abs_norm * mask).sum() / count,
                "offset_saturation_ratio": ((abs_norm > 0.95) & mask).sum() / count,
                "mean_bev_displacement_cells": (
                    offset.abs() * sensitivity.reshape(batch_cams, 1, height, width)
                    * mask).sum() / count,
                "invalid_ray_ratio": 1 - valid_ray.float().mean(),
            }
        return offset, regularizer, geometry, stats
