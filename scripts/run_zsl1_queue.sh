#!/usr/bin/env bash
set -euo pipefail

source /home/a6000/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd /home/a6000/Public/pan/robot_lab

PHASE1_TASK="RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1-Phase1-v0"
PHASE2_TASK="RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1-v0"
PHASE3_TASK="RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1-Phase1-ScanCritic-v0"

printf "[%s] Waiting for Phase1 (%s) to finish...\n" "$(date -Iseconds)" "$PHASE1_TASK"
while pgrep -f "train.py --task=${PHASE1_TASK}" >/dev/null 2>&1; do
  sleep 60
  printf "[%s] Phase1 still running...\n" "$(date -Iseconds)"
done

printf "[%s] Phase1 finished. Starting Phase2 (%s).\n" "$(date -Iseconds)" "$PHASE2_TASK"
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=${PHASE2_TASK} \
  --headless \
  --max_iterations 50000

printf "[%s] Phase2 finished. Starting Phase3 (%s).\n" "$(date -Iseconds)" "$PHASE3_TASK"
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=${PHASE3_TASK} \
  --headless \
  --max_iterations 50000

printf "[%s] Phase3 finished. Starting Phase4 (500Hz rough).\n" "$(date -Iseconds)"
PHASE4_TASK="RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1-500Hz-v0"
PHASE4_MAX_ITERS=50000
PHASE4_RETRIES=3
PHASE4_SLEEP=60

for attempt in $(seq 1 $PHASE4_RETRIES); do
  printf "[%s] Phase4 attempt %s/%s ...\n" "$(date -Iseconds)" "$attempt" "$PHASE4_RETRIES"
  python scripts/reinforcement_learning/rsl_rl/train.py \
    --task=${PHASE4_TASK} \
    --headless \
    --max_iterations ${PHASE4_MAX_ITERS}
  exit_code=$?
  if [ $exit_code -eq 0 ]; then
    printf "[%s] Phase4 finished successfully.\n" "$(date -Iseconds)"
    break
  fi
  printf "[%s] Phase4 failed (exit $exit_code). Retrying in ${PHASE4_SLEEP}s...\n" "$(date -Iseconds)"
  sleep ${PHASE4_SLEEP}
done

printf "[%s] Phase4 finished. Starting Phase5 (Rough Tuned).\n" "$(date -Iseconds)"
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1-Tuned-v0 \
  --headless \
  --max_iterations 50000

printf "[%s] Phase5 finished. All done.\n" "$(date -Iseconds)"
