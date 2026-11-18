#!/usr/bin/env bash

#SBATCH --job-name=diffusion
#SBATCH --output=diffusion_test_%j.log
#SBATCH --error=diffusion_test_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=eleni.smyrniou@deltares.nl

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 ms5_ragss/ml/train_figure.py --descriptions section_descriptions.json --device cuda --steps 3000 --batch 16 --holdout 9 --out ml_figure_holdout9.png
