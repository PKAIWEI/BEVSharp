"""Forward bilinear BEV scatter with differentiable XY weights."""
import torch


def bilinear_pooling(geom_xyz, features, voxel_size, voxel_coord, voxel_num,
                     ray_valid=None, return_stats=False):
    """Scatter [B,Cam,D,H,W,C] features into [B,C,Ny,Nx].

    XY centers are (voxel_coord_x, voxel_coord_y). Invalid XY neighbors are
    dropped without renormalization. Z uses the original BEVHeight truncation mask.
    """
    if features.dtype != torch.float32 or geom_xyz.dtype != torch.float32:
        raise TypeError("Bilinear pooling requires FP32 geometry and features")
    batch, cams, depth, height, width, channels = features.shape
    nx, ny, nz = (int(v) for v in voxel_num.tolist())
    xyz = geom_xyz.reshape(batch, -1, 3)
    feat = features.reshape(batch, -1, channels)
    finite = torch.isfinite(xyz).all(-1)
    safe_xyz = torch.where(finite.unsqueeze(-1), xyz, torch.zeros_like(xyz))
    qx = (safe_xyz[..., 0] - voxel_coord[0]) / voxel_size[0]
    qy = (safe_xyz[..., 1] - voxel_coord[1]) / voxel_size[1]
    x0 = torch.floor(qx)
    y0 = torch.floor(qy)
    tx = qx - x0
    ty = qy - y0
    zi = torch.trunc((safe_xyz[..., 2] -
                      (voxel_coord[2] - voxel_size[2] / 2)) / voxel_size[2])
    valid = finite & (zi >= 0) & (zi < nz)
    if ray_valid is not None:
        valid = valid & ray_valid.reshape(batch, -1)
    output = feat.new_zeros(batch, ny * nx, channels)
    dropped = 0
    valid_neighbors = 0
    for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x = x0.long() + ox
        y = y0.long() + oy
        wx = tx if ox else 1 - tx
        wy = ty if oy else 1 - ty
        neighbor_valid = valid & (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        index = (y * nx + x).clamp(0, ny * nx - 1)
        contribution = feat * (wx * wy * neighbor_valid).unsqueeze(-1)
        output.scatter_add_(1, index.unsqueeze(-1).expand(-1, -1, channels),
                            contribution)
        if return_stats:
            with torch.no_grad():
                dropped += (valid & ~neighbor_valid).sum()
                valid_neighbors += valid.sum()
    output = output.transpose(1, 2).reshape(batch, channels, ny, nx)
    if not return_stats:
        return output
    stats = {
        "invalid_ray_ratio": (1 - ray_valid.float().mean()) if ray_valid is not None
                             else feat.new_zeros(()),
        "out_of_bounds_neighbor_ratio": dropped.float() / valid_neighbors.clamp_min(1),
        "nonfinite_point_count": (~finite).sum(),
    }
    return output, stats
