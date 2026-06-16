# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Phase 1 rough locomotion: flat, slopes, mild rough, small steps — no random box grid."""

import isaaclab.terrains as terrain_gen
from isaaclab.utils import configclass

from .rough_env_cfg import ZsibotZSL1RoughEnvCfg

ZSIBOT_ZSL1_PHASE1_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(
            proportion=0.30,
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.25,
            noise_range=(0.01, 0.04),
            noise_step=0.02,
            border_width=0.25,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, 0.35),
            platform_width=2.0,
            border_width=0.25,
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, 0.35),
            platform_width=2.0,
            border_width=0.25,
        ),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.075,
            step_height_range=(0.03, 0.09),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.075,
            step_height_range=(0.03, 0.09),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
    },
)


@configclass
class ZsibotZSL1Phase1RoughEnvCfg(ZsibotZSL1RoughEnvCfg):
    """Rough locomotion curriculum without ``MeshRandomGridTerrainCfg`` (box obstacles)."""

    def __post_init__(self):
        super().__post_init__()

        # Critic: disable height scan so observation sizes match ``ZsibotZSL1FlatEnvCfg``. Required to
        # ``runner.load()`` flat pretrained checkpoints (actor+critic) without shape errors.
        #
        # Training on slopes / mild rough / small steps without height_scan is still valid:
        # - Policy is already blind in ZSL1 rough (no policy height_scan): it uses proprioception
        #   (joint pos/vel, projected gravity, base angular velocity, contacts, velocity commands).
        #   Terrain geometry affects physics and those signals, so the policy can learn adaptation.
        # - Height scan on the critic only helps value estimation (often better sample efficiency);
        #   removing it does not remove contact with real terrain. Expect comparable asymptotic
        #   skill with enough iterations, or enable height on critic for scratch training without flat init.
        self.observations.critic.height_scan = None

        self.scene.terrain.terrain_generator = ZSIBOT_ZSL1_PHASE1_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = 3

        self.events.randomize_apply_external_force_torque.params["force_range"] = (-12.0, 12.0)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-12.0, 12.0)

        self.events.randomize_push_robot.interval_range_s = (5.0, 9.0)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-0.8, 0.8), "y": (-0.8, 0.8)}

        if self.__class__.__name__ == "ZsibotZSL1Phase1RoughEnvCfg":
            self.disable_zero_weight_rewards()
