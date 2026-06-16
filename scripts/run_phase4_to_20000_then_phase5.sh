#!/usr/bin/env bash
set -euo pipefail

source /home/a6000/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd /home/a6000/Public/pan/robot_lab

# Resume Phase4 and stop at total iteration 20000.
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1-500Hz-v0 \
  --resume \
  --load_run 2026-04-08_10-27-31 \
  --checkpoint model_8500.pt \
  --headless \
  --max_iterations 11500

# Then run Phase5 tuned rough.
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1-Tuned-v0 \
  --headless \
  --max_iterations 50000
