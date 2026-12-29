#!/bin/bash
# SLURM job by Jiyoon Pyo, 2022. Submit it from this folder: sbatch run.sh
#
#SBATCH --job-name=speech_audio_final
#SBATCH --output=output.out
#SBATCH --gres=gpu:tesla:1
#SBATCH --ntasks=1
#SBATCH --gres-flags=enforce-binding
#SBATCH --nodes=1-1
#SBATCH --mem=20gb

export LD_LIBRARY_PATH=/usr/local/cuda/lib64/

python phoneme_pitch_extract.py
