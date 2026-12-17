"""EngineAI T800 constants.

MJCF: EngineAI GMR assets (github.com/engineai-robotics/GMR, assets/engineai_t800),
converted by name-tagging collision geoms, adding IMU sensors and dropping the
built-in motors (actuators below own the PD loop).
Actuator gains, armatures, effort limits, default pose and action scales follow
EngineAI's official Isaac Lab tracking config
(github.com/engineai-robotics/engineai_rl_lab, tasks/tracking/robots/t800.py).
The official config's 1-3 step actuator delay is not modelled here.
"""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

T800_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "engineai_t800" / "xmls" / "t800.xml"
)
assert T800_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(T800_XML))


# Motor specs (EngineAI).
EFFORT_Q300HL = 415.0  # hip pitch, knee pitch
EFFORT_Q300H = 370.0  # hip roll
EFFORT_Q200H = 222.0  # hip yaw, torso yaw
EFFORT_Q50H = 160.0  # ankles, shoulders, elbow pitch
EFFORT_Q25H = 52.0  # elbow yaw, head

ARMATURE_Q300HL = 0.2427264
ARMATURE_Q300H = 0.14110848
ARMATURE_Q200H = 0.0448737
ARMATURE_Q50H = 0.0354625
ARMATURE_Q25H = 0.00671625

T800_ACTUATOR_HIP_PITCH_KNEE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_HIP_PITCH_[LR]", ".*_KNEE_PITCH_[LR]"),
  stiffness=180.0,
  damping=5.0,
  effort_limit=EFFORT_Q300HL * 0.95,
  armature=ARMATURE_Q300HL,
)
T800_ACTUATOR_HIP_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=("J01_HIP_ROLL_L", "J07_HIP_ROLL_R"),
  stiffness=100.0,
  damping=3.0,
  effort_limit=EFFORT_Q300H,
  armature=ARMATURE_Q300H,
)
T800_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=("J02_HIP_YAW_L", "J08_HIP_YAW_R"),
  stiffness=100.0,
  damping=3.0,
  effort_limit=EFFORT_Q200H,
  armature=ARMATURE_Q200H,
)
T800_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ANKLE_(PITCH|ROLL)_[LR]",),
  stiffness=40.0,
  damping=2.0,
  effort_limit=EFFORT_Q50H,
  armature=ARMATURE_Q50H,
)
T800_ACTUATOR_TORSO = BuiltinPositionActuatorCfg(
  target_names_expr=("J12_TORSO_YAW",),
  stiffness=100.0,
  damping=3.0,
  effort_limit=EFFORT_Q200H,
  armature=ARMATURE_Q200H,
)
T800_ACTUATOR_ARM = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_SHOULDER_(PITCH|ROLL|YAW)_[LR]", ".*_ELBOW_PITCH_[LR]"),
  stiffness=50.0,
  damping=0.3,
  effort_limit=EFFORT_Q50H,
  armature=ARMATURE_Q50H,
)
T800_ACTUATOR_HEAD_ELBOW_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ELBOW_YAW_[LR]", "J23_HEAD_PITCH", "J24_HEAD_YAW"),
  stiffness=50.0,
  damping=0.3,
  effort_limit=EFFORT_Q25H,
  armature=ARMATURE_Q25H,
)

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 1.06),
  joint_pos={
    ".*_HIP_PITCH_[LR]": -0.06,
    ".*_KNEE_PITCH_[LR]": 0.12,
    ".*_ANKLE_PITCH_[LR]": -0.06,
    "J14_SHOULDER_ROLL_L": 0.15,
    "J19_SHOULDER_ROLL_R": -0.15,
    ".*_ELBOW_PITCH_[LR]": -0.25,
  },
  joint_vel={".*": 0.0},
)

_FOOT = r"^(left|right)_foot_(fore|hind|heel)_collision$"

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={_FOOT: 3, ".*_collision": 1},
  priority={_FOOT: 1, ".*": 0},
  friction={_FOOT: (0.6,)},
)

T800_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    T800_ACTUATOR_HIP_PITCH_KNEE,
    T800_ACTUATOR_HIP_ROLL,
    T800_ACTUATOR_HIP_YAW,
    T800_ACTUATOR_ANKLE,
    T800_ACTUATOR_TORSO,
    T800_ACTUATOR_ARM,
    T800_ACTUATOR_HEAD_ELBOW_YAW,
  ),
  soft_joint_pos_limit_factor=0.9,
)

T800_FOOT_GEOMS = _FOOT


def get_t800_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=T800_ARTICULATION,
  )


# Per-joint action scales from EngineAI's official tracking config.
T800_ACTION_SCALE: dict[str, float] = {
  ".*_HIP_PITCH_[LR]": 0.5,
  ".*_HIP_ROLL_[LR]": 0.2,
  ".*_HIP_YAW_[LR]": 0.2,
  ".*_KNEE_PITCH_[LR]": 0.5,
  ".*_ANKLE_PITCH_[LR]": 0.5,
  ".*_ANKLE_ROLL_[LR]": 0.2,
  "J12_TORSO_YAW": 0.2,
  ".*_SHOULDER_PITCH_[LR]": 0.2,
  ".*_SHOULDER_ROLL_[LR]": 0.2,
  ".*_SHOULDER_YAW_[LR]": 0.05,
  ".*_ELBOW_PITCH_[LR]": 0.2,
  ".*_ELBOW_YAW_[LR]": 0.05,
  "J23_HEAD_PITCH": 0.2,
  "J24_HEAD_YAW": 0.2,
}
