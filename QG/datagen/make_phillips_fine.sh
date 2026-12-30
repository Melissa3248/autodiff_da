#!/bin/bash
#SBATCH --job-name=qg_fine_dt005
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/share/data/willett-group/maadrian/ad-filtering/AD-3DVar/QG/datagen/logs/qg_fine_dt005_%j.out

# Fine-cadence continuation of phillips_qg_U1_seed0_N48x96:
#   snap_dt 0.05, 2500 t.u., 50,000 snapshots, float64 PV.
# CPU with 1 thread (the grid is small). Checkpoints every 1000 snapshots;
# resubmit to resume.
set -uo pipefail
cd /share/data/willett-group/maadrian/ad-filtering/AD-3DVar || exit 1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
echo "node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  start $(date)"

/home-nfs/maadrian/mc3/bin/python QG/datagen/make_phillips_fine.py \
    --prod_time 2500 \
    --snap_dt 0.05 \
    --dt 0.0025 \
    --ckpt_every 1000 \
    --device cpu
rc=$?
echo "[exit $rc]  finish $(date)"
exit $rc
