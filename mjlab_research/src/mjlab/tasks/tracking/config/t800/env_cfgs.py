"""EngineAI T800 flat tracking environment configuration.

Body set, anchor, reward stds, termination thresholds, CoM range and action-rate
weight follow EngineAI's official Isaac Lab config
(engineai_rl_lab/tasks/tracking/config/t800/flat_env_cfg.py).
"""

from mjlab.asset_zoo.robots import T800_ACTION_SCALE, get_t800_robot_cfg
from mjlab.asset_zoo.robots.engineai_t800.t800_constants import T800_FOOT_GEOMS
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

T800_BODY_NAMES = (
  "LINK_BASE",
  "LINK_HIP_ROLL_L",
  "LINK_KNEE_PITCH_L",
  "LINK_ANKLE_ROLL_L",
  "LINK_HIP_ROLL_R",
  "LINK_KNEE_PITCH_R",
  "LINK_ANKLE_ROLL_R",
  "LINK_WAIST_YAW",
  "LINK_SHOULDER_ROLL_L",
  "LINK_ELBOW_YAW_L",
  "LINK_WRIST_END_L",
  "LINK_SHOULDER_ROLL_R",
  "LINK_ELBOW_YAW_R",
  "LINK_WRIST_END_R",
  "LINK_HEAD_YAW",
)
T800_EE_BODIES = (
  "LINK_ANKLE_ROLL_L",
  "LINK_ANKLE_ROLL_R",
  "LINK_WRIST_END_L",
  "LINK_WRIST_END_R",
)


def engineai_t800_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": get_t800_robot_cfg()}
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="LINK_BASE", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="LINK_BASE", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = T800_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "LINK_BASE"
  motion_cmd.body_names = T800_BODY_NAMES

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = T800_FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = ("LINK_WAIST_YAW",)
  cfg.events["base_com"].params["ranges"] = {0: (-0.1, 0.1), 1: (-0.1, 0.1), 2: (-0.1, 0.1)}

  cfg.rewards["motion_global_root_pos"].params["std"] = 0.45
  cfg.rewards["motion_body_pos"].params["std"] = 0.45
  cfg.rewards["action_rate_l2"].weight = -0.03

  cfg.terminations["anchor_pos"].params["threshold"] = 0.35
  cfg.terminations["ee_body_pos"].params["threshold"] = 0.35
  cfg.terminations["ee_body_pos"].params["body_names"] = T800_EE_BODIES

  cfg.viewer.body_name = "LINK_BASE"

  if not has_state_estimation:
    cfg.observations["actor"] = ObservationGroupCfg(
      terms={
        k: v
        for k, v in cfg.observations["actor"].terms.items()
        if k not in ["motion_anchor_pos_b", "base_lin_vel"]
      },
      concatenate_terms=True,
      enable_corruption=True,
    )
    cfg.rewards["action_rate_l2"].weight = -0.075

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg
