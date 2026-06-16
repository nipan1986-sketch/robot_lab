# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Phase 1 terrain with critic height scan: for scratch training only (do not load flat checkpoints)."""

from isaaclab.utils import configclass

from .phase1_rough_env_cfg import ZSIBOT_ZSL1_PHASE1_TERRAIN_CFG
from .rough_env_cfg import ZsibotZSL1RoughEnvCfg


@configclass
class ZsibotZSL1Phase1RoughScanCriticEnvCfg(ZsibotZSL1RoughEnvCfg):
    """Same Phase 1 tiles and disturbance settings as ``ZsibotZSL1Phase1RoughEnvCfg``.

    Unlike ``ZsibotZSL1Phase1RoughEnvCfg``, the critic keeps ``height_scan`` (default rough layout).
    Train from scratch; actor/critic tensor shapes do not match flat pretrained runs.
    """

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_generator = ZSIBOT_ZSL1_PHASE1_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = 3

        self.events.randomize_apply_external_force_torque.params["force_range"] = (-12.0, 12.0)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-12.0, 12.0)

        self.events.randomize_push_robot.interval_range_s = (5.0, 9.0)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-0.8, 0.8), "y": (-0.8, 0.8)}

        if self.__class__.__name__ == "ZsibotZSL1Phase1RoughScanCriticEnvCfg":
            self.disable_zero_weight_rewards()
