"""ONNX-exportable implementation of the GridSample variant used by DETR."""

import torch
from torch.nn import functional as F


def grid_sample(value, grid, mode="bilinear", padding_mode="zeros", align_corners=False, *, pad_features=True):
    """Sample four neighbors with zero padding and half-pixel coordinates."""
    if (mode, padding_mode, align_corners) != ("bilinear", "zeros", False):
        raise ValueError("DETR export only supports bilinear GridSample with zero padding and align_corners=False")

    batch, channels, height, width = value.shape
    queries, points = grid.shape[1:3]
    x = ((grid[..., 0] + 1) * width * 0.5 - 0.5).clamp(-1, width).reshape(batch, -1)
    y = ((grid[..., 1] + 1) * height * 0.5 - 0.5).clamp(-1, height).reshape(batch, -1)

    # Casting truncates towards zero. The only possible negative floor is -1.
    left = torch.where(x < 0, -1, x.to(torch.int64))
    top = torch.where(y < 0, -1, y.to(torch.int64))
    fraction_x = x - left.to(x.dtype)
    fraction_y = y - top.to(y.dtype)
    if not pad_features:
        return sample_unpadded(value, left, top, fraction_x, fraction_y, queries, points)

    # Use one zero border and a flat Gather with one-dimensional indices.
    # At the outer border the contribution of the clipped second neighbor is zero.
    stride = width + 2
    upper = (top + 1) * stride
    lower = (top + 2).clamp(max=height + 1) * stride
    x0 = left + 1
    x1 = (left + 2).clamp(max=width + 1)
    batch_offset = torch.arange(batch, device=value.device).reshape(-1, 1) * ((height + 2) * stride)
    indices = torch.stack((upper + x0, upper + x1, lower + x0, lower + x1), dim=-1)
    indices = (indices + batch_offset.unsqueeze(-1)).reshape(-1)
    padded = F.pad(value, (1, 1, 1, 1)).permute(0, 2, 3, 1).reshape(-1, channels)
    neighbors = torch.index_select(padded, 0, indices).reshape(batch, -1, 4, channels)
    weights = torch.stack((
        (1 - fraction_x) * (1 - fraction_y), fraction_x * (1 - fraction_y),
        (1 - fraction_x) * fraction_y, fraction_x * fraction_y,
    ), dim=-1)
    return (neighbors * weights.unsqueeze(-1)).sum(dim=2).transpose(1, 2).reshape(
        batch, channels, queries, points,
    )


def sample_unpadded(value, left, top, fraction_x, fraction_y, queries, points):
    """Mask outside neighbors and use a rank-3 data transpose for RT-DETRv2."""
    batch, channels, height, width = value.shape
    right, bottom = left + 1, top + 1
    left_weight = (1 - fraction_x) * (left >= 0) * (left < width)
    right_weight = fraction_x * (right >= 0) * (right < width)
    top_weight = (1 - fraction_y) * (top >= 0) * (top < height)
    bottom_weight = fraction_y * (bottom >= 0) * (bottom < height)
    weights = torch.stack((
        left_weight * top_weight, right_weight * top_weight,
        left_weight * bottom_weight, right_weight * bottom_weight,
    ), dim=-1)

    x0 = left.clamp(0, width - 1)
    x1 = right.clamp(0, width - 1)
    upper = top.clamp(0, height - 1) * width
    lower = bottom.clamp(0, height - 1) * width
    batch_offset = torch.arange(batch, device=value.device).reshape(-1, 1, 1) * (height * width)
    indices = torch.stack((upper + x0, upper + x1, lower + x0, lower + x1), dim=-1)
    indices = (indices + batch_offset).reshape(-1)
    spatial = value.reshape(batch, channels, height * width).transpose(1, 2).reshape(-1, channels)
    neighbors = torch.index_select(spatial, 0, indices).reshape(batch, -1, 4, channels)
    return (neighbors * weights.unsqueeze(-1)).sum(dim=2).transpose(1, 2).reshape(
        batch, channels, queries, points,
    )
