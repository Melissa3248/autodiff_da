#!/bin/bash
#SBATCH --job-name=c0_btu50_up
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/share/data/willett-group/maadrian/ad-filtering/AD-3DVar/QG/models/c0_btu50_up_%j.out

# Climatology (C0 background snapshots) of the BTU50 model: beta, tau_f, U
# scaled by 1.5 (holds xi = beta/U and tau_f/U at truth), nu, kd, jac_scale at
# truth. Starts from a truth snapshot and discards 200 t.u. of spin-up.
set -uo pipefail
REPO=/share/data/willett-group/maadrian/ad-filtering/AD-3DVar
PY=/home-nfs/maadrian/mc3/bin/python
cd "$REPO"
export PYTHONUNBUFFERED=1
echo "node $(hostname)  start $(date)"

$PY QG/models/make_c0_snaps.py \
    QG/models/phillips_qg_perturbed_btu50_up.pt \
    QG/models/c0_snaps_btu50_up.pt \
    200.0
echo "[exit $?]"
echo; echo "finish $(date)"
