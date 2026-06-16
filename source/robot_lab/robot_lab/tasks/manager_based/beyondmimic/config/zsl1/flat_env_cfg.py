# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0
"""ZSL1 (智身 / rl_sar D1) BeyondMimic flat env: imitate a retargeted dog gait.

Reuses the robot-agnostic BeyondMimic framework (MotionCommand + tracking
rewards in tracking_env_cfg/mdp). Only ZSL1-specific bindings live here; the
G1 config was used purely as a structural template -- nothing humanoid remains.
"""
import os

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from robot_lab.assets.zsibot import ZSIBOT_ZSL1_CFG
from robot_lab.tasks.manager_based.beyondmimic.tracking_env_cfg import BeyondMimicEnvCfg

# NOTE: ZSL1 *joint* names use FAR/FBL/RAR/RBL, but *link/body* names use FR/FL/RR/RL.
#   FAR(front-right)=FR  FBL(front-left)=FL  RAR(rear-right)=RR  RBL(rear-left)=RL
_BODY_LEGS = ["FR", "FL", "RR", "RL"]
_FEET = [f"{l}_FOOT_LINK" for l in _BODY_LEGS]


@configclass
class ZsibotZSL1BeyondMimicFlatEnvCfg(BeyondMimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ---- robot ----
        self.scene.robot = ZSIBOT_ZSL1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # action scale matched to the working ZSL1 velocity task
        self.actions.joint_pos.scale = {".*_ABAD_JOINT": 0.125, "^(?!.*_ABAD_JOINT).*": 0.25}

        # ---- reference motion (NPZ produced by csv_to_npz_zsl1.py) ----
        self.commands.motion.motion_file = f"{os.path.dirname(__file__)}/motion/motion_dog_walk_pp.npz"
        self.commands.motion.anchor_body_name = "BASE_LINK"
        # bodies whose pose/vel are tracked: base + each leg's lower-leg(KNEE) + foot
        self.commands.motion.body_names = [
            "BASE_LINK",
            "FR_KNEE_LINK", "FR_FOOT_LINK",
            "FL_KNEE_LINK", "FL_FOOT_LINK",
            "RR_KNEE_LINK", "RR_FOOT_LINK",
            "RL_KNEE_LINK", "RL_FOOT_LINK",
        ]

        # match G1's working policy-obs toggles (no base lin vel / anchor pos in policy)
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None

        # ---- override the 3 G1-specific terms in the base cfg ----
        # COM randomization on the base body
        self.events.randomize_com_positions.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names="BASE_LINK"
        )
        # penalize contacts on everything EXCEPT the 4 feet
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=[r"^(?!.*_FOOT_LINK$).*$"]
        )
        # end-effector position-tracking termination uses the 4 feet
        self.terminations.ee_body_pos.params["body_names"] = _FEET

        self.episode_length_s = 10.0


@configclass
class ZsibotZSL1BeyondMimicTrotFlatEnvCfg(ZsibotZSL1BeyondMimicFlatEnvCfg):
    """Same task, trot reference. NOTE: trot approaches the ABAD +-28deg limit,
    so watch joint_pos_limits (weight -10) -- it may conflict with the reference."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = f"{os.path.dirname(__file__)}/motion/motion_dog_trot_pp.npz"


@configclass
class ZsibotZSL1BeyondMimicPaceFlatEnvCfg(ZsibotZSL1BeyondMimicFlatEnvCfg):
    """Same task, pace reference."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = f"{os.path.dirname(__file__)}/motion/motion_dog_pace_pp.npz"
