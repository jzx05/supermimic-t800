"""Gaussian-kernel tracking reward on world-frame bodies.

Mirrors ``mjlab.tasks.tracking.tracking_env_cfg.rewards``: each tracking term is
``weight * exp(-err_sq / std**2)``, plus the action-rate and joint-limit penalties;
body targets are re-anchored to the predicted root xy + yaw, matching
``MotionCommand.update_relative_body_poses`` and ``to_robot_heading``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from supermimic.utils.helpers import rotation_error_magnitude, small_matmul


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  aux_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Re-anchor target bodies to the predicted root xy + yaw in ``aux_state``.

  The frame keeps the target root's z and roll/pitch; velocities only rotate.
  """
  delta_pos = torch.cat([aux_state[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(aux_state[..., 3:7], quat_inv(target_quat[..., 0, :])))
  ).unsqueeze(-3)

  def rotate(vec: torch.Tensor) -> torch.Tensor:
    return small_matmul(delta_mat, vec.unsqueeze(-1))[..., 0]

  tgt_pos = delta_pos.unsqueeze(-2) + rotate(target_pos - target_pos[..., 0:1, :])
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat, rotate(target_lin_vel), rotate(target_ang_vel)


# Env reward-term names, in the order ``tracking_reward`` scores them.
TRACKING_TERMS = (
  "motion_global_root_pos",
  "motion_global_root_ori",
  "motion_body_pos",
  "motion_body_ori",
  "motion_body_lin_vel",
  "motion_body_ang_vel",
)


@dataclass(frozen=True)
class TrackingRewardParams:
  """Weights and kernel widths of the env's tracking reward."""

  weights: tuple[float, ...] = (0.5, 0.5, 1.0, 1.0, 1.0, 1.0)
  stds: tuple[float, ...] = (0.3, 0.4, 0.3, 0.4, 1.0, 3.14)
  action_rate_weight: float = 0.1
  joint_limit_weight: float = 2.0

  @classmethod
  def from_env_cfg(cls, rewards: dict) -> TrackingRewardParams:
    """Read the terms from an env's reward cfg so the WM reward stays in sync."""
    return cls(
      weights=tuple(float(rewards[n].weight) for n in TRACKING_TERMS),
      stds=tuple(float(rewards[n].params["std"]) for n in TRACKING_TERMS),
      action_rate_weight=-float(rewards["action_rate_l2"].weight),
      joint_limit_weight=-float(rewards["joint_limit"].weight),
    )


def tracking_reward(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  params: TrackingRewardParams = TrackingRewardParams(),
) -> torch.Tensor:
  """Gaussian-kernel reward matching the motion-tracking env.

  ``pred_*`` are the predicted bodies in the world frame and ``aux_state`` the
  predicted root pose the targets are re-anchored to.
  """
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    target_pos, target_quat, target_lin_vel, target_ang_vel, aux_state
  )

  errs = (
    torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1),
    rotation_error_magnitude(
      pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
    )
    ** 2,
    torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1),
    (rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1),
    torch.sum((pred_lin_vel - tgt_lin_vel) ** 2, dim=-1).mean(-1),
    torch.sum((pred_ang_vel - tgt_ang_vel) ** 2, dim=-1).mean(-1),
  )
  reward = sum(
    w * torch.exp(-err / std**2)
    for err, w, std in zip(errs, params.weights, params.stds, strict=True)
  )
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  return dt * (
    reward
    - params.action_rate_weight * action_rate
    - params.joint_limit_weight * joint_limit
  )
