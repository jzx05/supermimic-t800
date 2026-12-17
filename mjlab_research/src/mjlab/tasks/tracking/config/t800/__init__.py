from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from ..g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from .env_cfgs import engineai_t800_flat_tracking_env_cfg

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-EngineAI-T800",
  env_cfg=engineai_t800_flat_tracking_env_cfg(),
  play_env_cfg=engineai_t800_flat_tracking_env_cfg(play=True),
  rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
