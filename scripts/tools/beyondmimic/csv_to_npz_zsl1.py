# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0
"""Convert a ZSL1 retargeted reference CSV -> BeyondMimic NPZ (runs Isaac Sim FK).

Adapted from robot_lab's G1 csv_to_npz.py. Differences:
  * robot = ZSIBOT_ZSL1_CFG (quadruped) instead of G1.
  * joint order = ZSL1 12 joints, matching retarget/robot_config.JOINT_ORDER.
  * input CSV layout = our retarget output:  HEADER row, then
        t, base_x,base_y,base_z, qw,qx,qy,qz, <12 joints>
    (G1's loader expected no header, no t-column, and xyzw quat.)

Usage (inside the isaaclab conda env, from the robot_lab repo root):
    python csv_to_npz_zsl1.py -f motion_dog_walk_pp.csv --input_fps 50 --headless
NPZ is written next to the CSV (or --output_name). It stores ALL body
trajectories; the task config picks which bodies to track.
"""
import argparse

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="ZSL1 reference CSV -> BeyondMimic NPZ.")
parser.add_argument("--input_file", "-f", type=str, required=True)
parser.add_argument("--input_fps", type=int, default=50)
parser.add_argument("--frame_range", nargs=2, type=int, metavar=("START", "END"))
parser.add_argument("--output_name", type=str)
parser.add_argument("--output_fps", type=int, default=50)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if not args_cli.output_name:
    args_cli.output_name = args_cli.input_file.rsplit("/", 1)
    args_cli.output_name = ("/".join(args_cli.input_file.split("/")[:-1]) + "/" +
                            args_cli.input_file.split("/")[-1].replace(".csv", ".npz"))

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402

from robot_lab.assets.zsibot import ZSIBOT_ZSL1_CFG  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_slerp  # noqa: E402

# ZSL1 joint order == retarget/robot_config.JOINT_ORDER (FAR/FBL/RAR/RBL x ABAD/HIP/KNEE)
ZSL1_JOINT_ORDER = [
    "FAR_ABAD_JOINT", "FAR_HIP_JOINT", "FAR_KNEE_JOINT",
    "FBL_ABAD_JOINT", "FBL_HIP_JOINT", "FBL_KNEE_JOINT",
    "RAR_ABAD_JOINT", "RAR_HIP_JOINT", "RAR_KNEE_JOINT",
    "RBL_ABAD_JOINT", "RBL_HIP_JOINT", "RBL_KNEE_JOINT",
]


@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0),
    )
    robot: ArticulationCfg = ZSIBOT_ZSL1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


class MotionLoader:
    def __init__(self, motion_file, input_fps, output_fps, device, frame_range):
        self.motion_file = motion_file
        self.input_fps, self.output_fps = input_fps, output_fps
        self.input_dt, self.output_dt = 1.0 / input_fps, 1.0 / output_fps
        self.current_idx = 0
        self.device = device
        self.frame_range = frame_range
        self._load_motion()
        self._interpolate_motion()
        self._compute_velocities()

    def _load_motion(self):
        # our CSV has a HEADER row -> skiprows=1
        raw = np.loadtxt(self.motion_file, delimiter=",", skiprows=1)
        if self.frame_range is not None:
            raw = raw[self.frame_range[0] - 1 : self.frame_range[1]]
        motion = torch.from_numpy(raw).to(torch.float32).to(self.device)
        # layout: [t, base(3), quat_wxyz(4), dof(12)]
        self.motion_base_poss_input = motion[:, 1:4]
        self.motion_base_rots_input = motion[:, 4:8]          # already wxyz (no reorder!)
        self.motion_dof_poss_input = motion[:, 8:20]
        self.input_frames = motion.shape[0]
        self.duration = (self.input_frames - 1) * self.input_dt
        print(f"Motion loaded ({self.motion_file}), duration {self.duration:.3f}s, frames {self.input_frames}")

    def _interpolate_motion(self):
        times = torch.arange(0, self.duration, self.output_dt, device=self.device, dtype=torch.float32)
        self.output_frames = times.shape[0]
        i0, i1, blend = self._compute_frame_blend(times)
        self.motion_base_poss = self._lerp(self.motion_base_poss_input[i0], self.motion_base_poss_input[i1], blend.unsqueeze(1))
        self.motion_base_rots = self._slerp(self.motion_base_rots_input[i0], self.motion_base_rots_input[i1], blend)
        self.motion_dof_poss = self._lerp(self.motion_dof_poss_input[i0], self.motion_dof_poss_input[i1], blend.unsqueeze(1))
        print(f"Interpolated -> {self.output_frames} frames @ {self.output_fps}fps")

    def _lerp(self, a, b, blend):
        return a * (1 - blend) + b * blend

    def _slerp(self, a, b, blend):
        out = torch.zeros_like(a)
        for i in range(a.shape[0]):
            out[i] = quat_slerp(a[i], b[i], blend[i])
        return out

    def _compute_frame_blend(self, times):
        phase = times / self.duration
        i0 = (phase * (self.input_frames - 1)).floor().long()
        i1 = torch.minimum(i0 + 1, torch.tensor(self.input_frames - 1))
        blend = phase * (self.input_frames - 1) - i0
        return i0, i1, blend

    def _compute_velocities(self):
        self.motion_base_lin_vels = torch.gradient(self.motion_base_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_dof_vels = torch.gradient(self.motion_dof_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_base_ang_vels = self._so3_derivative(self.motion_base_rots, self.output_dt)

    def _so3_derivative(self, rotations, dt):
        q_prev, q_next = rotations[:-2], rotations[2:]
        q_rel = quat_mul(q_next, quat_conjugate(q_prev))
        omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
        return torch.cat([omega[:1], omega, omega[-1:]], dim=0)

    def get_next_state(self):
        s = (
            self.motion_base_poss[self.current_idx : self.current_idx + 1],
            self.motion_base_rots[self.current_idx : self.current_idx + 1],
            self.motion_base_lin_vels[self.current_idx : self.current_idx + 1],
            self.motion_base_ang_vels[self.current_idx : self.current_idx + 1],
            self.motion_dof_poss[self.current_idx : self.current_idx + 1],
            self.motion_dof_vels[self.current_idx : self.current_idx + 1],
        )
        self.current_idx += 1
        reset = self.current_idx >= self.output_frames
        if reset:
            self.current_idx = 0
        return s, reset


def run_simulator(sim, scene):
    motion = MotionLoader(args_cli.input_file, args_cli.input_fps, args_cli.output_fps, sim.device, args_cli.frame_range)
    robot = scene["robot"]
    robot_joint_indexes = robot.find_joints(ZSL1_JOINT_ORDER, preserve_order=True)[0]

    log = {"fps": [args_cli.output_fps], "joint_pos": [], "joint_vel": [],
           "body_pos_w": [], "body_quat_w": [], "body_lin_vel_w": [], "body_ang_vel_w": []}
    file_saved = False

    while simulation_app.is_running():
        (bp, br, blv, bav, dp, dv), reset = motion.get_next_state()
        root = robot.data.default_root_state.clone()
        root[:, :3] = bp
        root[:, :2] += scene.env_origins[:, :2]
        root[:, 3:7] = br
        root[:, 7:10] = blv
        root[:, 10:] = bav
        robot.write_root_state_to_sim(root)
        jp = robot.data.default_joint_pos.clone()
        jv = robot.data.default_joint_vel.clone()
        jp[:, robot_joint_indexes] = dp
        jv[:, robot_joint_indexes] = dv
        robot.write_joint_state_to_sim(jp, jv)
        sim.render()
        scene.update(sim.get_physics_dt())

        if not file_saved:
            log["joint_pos"].append(robot.data.joint_pos[0, :].cpu().numpy().copy())
            log["joint_vel"].append(robot.data.joint_vel[0, :].cpu().numpy().copy())
            log["body_pos_w"].append(robot.data.body_pos_w[0, :].cpu().numpy().copy())
            log["body_quat_w"].append(robot.data.body_quat_w[0, :].cpu().numpy().copy())
            log["body_lin_vel_w"].append(robot.data.body_lin_vel_w[0, :].cpu().numpy().copy())
            log["body_ang_vel_w"].append(robot.data.body_ang_vel_w[0, :].cpu().numpy().copy())

        if reset and not file_saved:
            file_saved = True
            for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
                log[k] = np.stack(log[k], axis=0)
            np.savez(args_cli.output_name, **log)
            print("[INFO]: NPZ saved ->", args_cli.output_name)
            break


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 1.0 / args_cli.output_fps
    sim = SimulationContext(sim_cfg)
    scene = InteractiveScene(ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0))
    sim.reset()
    print("[INFO]: Setup complete...")
    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
