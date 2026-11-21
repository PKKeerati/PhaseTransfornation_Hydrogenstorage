#!/bin/bash -l
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 04:00:00
#SBATCH -J mace-E
#SBATCH -A pv911007
#SBATCH --output=mace_energy_%j.out

# MACE energy of every frame of the 12 plain-MD runs. Usage:
#   sbatch mace_energy_eval.sh                       # all 12 runs
#   sbatch -p gpu-devel -t 00:30:00 mace_energy_eval.sh soap.2.md.001   # one run (test)

module purge
module load Mamba/23.11.0-0
ENV=/project/lt200205-energy/envs/03-umlips/05-mace
conda activate $ENV
export OMP_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True   # float64 OOMs at 5184 atoms on a 40 GB A100
cd "$SLURM_SUBMIT_DIR"

SRC=/project/lt200362-hydrog/share/from_boss_to_rk/render/output_try_md_on_medium_and_large_size
if [ $# -gt 0 ]; then FILES=$(for s in "$@"; do echo $SRC/$s.diff.extxyz; done)
else FILES=$(ls $SRC/soap.*.md.*.diff.extxyz); fi

nvidia-smi --query-gpu=name,memory.total --format=csv
$ENV/bin/python mace_energy_eval.py $FILES --model A3g4_ft_MACE_mh_stagetwo.model --head Default --dtype float32 --out results
