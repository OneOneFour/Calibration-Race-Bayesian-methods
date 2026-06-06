#!/bin/bash
#SBATCH -p serc 
#SBATCH --job-name hmcalib
#SBATCH -c 48
#SBATCH --mem 64G
#SBATCH --time 12:00:00
#SBATCH --output /scratch/users/robcking/loghmcalib.out
#SBATCH --error /scratch/users/robcking/loghmcalib.err
set -e 
apptainer exec --env PROMPT_COMMAND= /home/groups/aditis2/apptainer_images/jax.sif /home/groups/aditis2/robcking/bayes_race/.venv/bin/python /home/groups/aditis2/robcking/bayes_race/calib_race_hm_l63.py
echo "done" 
