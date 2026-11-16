"""Quaternion maths for batches of worlds."""
import torch


def quat_rotate_inverse(q, v):
    """
    Rotate vectors from the world frame into the body frame.

    Args:
        q (torch.Tensor): Attitude of each world as a quaternion, scalar first.
        v (torch.Tensor): Vector of each world in the world frame.
    Returns:
        v (torch.Tensor): Vector of each world in the body frame.
    """
    w, xyz = q[:, :1], q[:, 1:]
    c = torch.cross(xyz, v, dim=-1)
    return v - 2.0 * w * c + 2.0 * torch.cross(xyz, c, dim=-1)


def quat_from_euler(roll, pitch, yaw):
    """
    Build quaternions from roll, pitch and yaw.

    Args:
        roll (torch.Tensor): Roll angle of each world in rad.
        pitch (torch.Tensor): Pitch angle of each world in rad.
        yaw (torch.Tensor): Yaw angle of each world in rad.
    Returns:
        q (torch.Tensor): Attitude of each world as a quaternion, scalar first.
    """
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    return torch.stack([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dim=1)
