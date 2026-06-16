# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0
"""Domain-randomization-hardened variants of the ZSL1 BeyondMimic tasks.

Phase-1 (sim2real-gap closing, after real-robot balance loss): the base task
already has push perturbation + observation noise; this widens the actuator/mass
DR ranges, makes pushes more frequent, and ADDS a Pace-DR variant (deployed pace
was trained without actuator DR). Latency / identified-center DR are phase-2.
"""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.utils import configclass

import robot_lab.tasks.manager_based.beyondmimic.mdp as mdp

from .flat_env_cfg import (
    ZsibotZSL1BeyondMimicFlatEnvCfg,
    ZsibotZSL1BeyondMimicTrotFlatEnvCfg,
    ZsibotZSL1BeyondMimicPaceFlatEnvCfg,
)

# the 12 actuated joints (exclude fixed FOOT joints)
_ACT_JOINTS = ".*_(ABAD|HIP|KNEE)_JOINT"


def _add_dr(cfg):
    """Attach Chapter-3 domain randomization (phase-1 widened) to a BeyondMimic env cfg."""
    # (1) rotor inertia (armature) + Coulomb friction -- URDF=0, the core sim2real gap (widened)
    cfg.events.dr_joint_params = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[_ACT_JOINTS]),
            "armature_distribution_params": (0.001, 0.008),
            "friction_distribution_params": (0.0, 0.7),
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    # (2) actuator PD gains -- motor strength + viscous damping uncertainty (widened)
    cfg.events.dr_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[_ACT_JOINTS]),
            "stiffness_distribution_params": (0.7, 1.4),
            "damping_distribution_params": (0.5, 1.6),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    # (3) base payload mass uncertainty (widened)
    cfg.events.dr_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="BASE_LINK"),
            "mass_distribution_params": (-1.0, 2.5),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    # (4) widen ground friction range (base cfg already randomizes material)
    cfg.events.randomize_rigid_body_material.params["static_friction_range"] = (0.3, 1.6)
    cfg.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.3, 1.3)
    # (5) more frequent pushes (base already pushes via randomize_push_robot)
    cfg.events.randomize_push_robot.interval_range_s = (0.5, 2.0)
    # (6) PHASE-2: control latency -- the dominant sim2real gap. Swap the DCMotor leg
    # actuator for a DelayedPDActuator (DCMotor ~= ideal-PD at walking joint speeds, well
    # below velocity_limit=28). Randomized 0-6 physics steps (sim.dt=0.005 -> 0-30 ms).
    cfg.scene.robot.actuators["base_legs"] = DelayedPDActuatorCfg(
        joint_names_expr=[".*_ABAD_JOINT", ".*_HIP_JOINT", ".*_KNEE_JOINT"],
        effort_limit=28.0,
        velocity_limit=28.0,
        stiffness=20.0,
        damping=0.7,
        friction=0.0,
        min_delay=0,
        max_delay=6,
    )
    return cfg


@configclass
class ZsibotZSL1BeyondMimicWalkDRFlatEnvCfg(ZsibotZSL1BeyondMimicFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_dr(self)


@configclass
class ZsibotZSL1BeyondMimicTrotDRFlatEnvCfg(ZsibotZSL1BeyondMimicTrotFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_dr(self)


@configclass
class ZsibotZSL1BeyondMimicPaceDRFlatEnvCfg(ZsibotZSL1BeyondMimicPaceFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_dr(self)
