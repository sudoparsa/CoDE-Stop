#!/bin/bash
#SBATCH --job-name=codestop
#SBATCH --output output.log
#SBATCH --error error.log
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --qos=scavenger
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --mem=32G
#SBATCH --array=0-9


# Source environment variables
source env_vars.sh # NOTE: adjust python executable and project root here
cd $PROJECT_ROOT

srun $PYTHON_EXEC inference.py \
    --model qwen-4b \
    --dataset gpqad \
    --method codestop \
    --num-chunks 10 \
    --chunk-idx $SLURM_ARRAY_TASK_ID \
    -B 32768 \
    -N 1 \
    --conf-threshold 0.95 \
    --stop-word Alternatively \
    --ewt True \
    --cp-cache False \
    --degen-threshold 9.5 \
    --ramp-steps 1 \
    --ramp-min 0.9
    # --threshold 0.0001 \
    # --warmup-steps 5 \
    # --entropy-decoding-steps 2 \
    # --entropy-rollouts 1 \
    # --timescale 10
    # --alpha 0.2 \

wait
