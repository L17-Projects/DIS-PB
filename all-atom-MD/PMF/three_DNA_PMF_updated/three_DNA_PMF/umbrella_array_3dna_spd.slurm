#!/bin/bash
#SBATCH --job-name=3dna_umbrella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=60GB
#SBATCH --time=2-00:00:00
#SBATCH --no-requeue
#SBATCH --array=0-149%12
#SBATCH --output=umbrella_3dna_%A_%a.out


set -euo pipefail


# ============================================================
# ENVIRONMENT
# ============================================================

cd "${SLURM_SUBMIT_DIR:-$PWD}"
# Configure the local LAMMPS environment before submission.
if [[ -f ./setup_torch_env.sh ]]; then
    source ./setup_torch_env.sh
fi

echo "HOSTNAME=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

nvidia-smi

python - <<'PY'
import os, torch
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch.cuda.is_available():", torch.cuda.is_available())
print("torch.cuda.device_count():", torch.cuda.device_count())
PY


# ============================================================
# CPU / MPI SETTINGS
# ============================================================

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=spread
export OMP_PLACES=cores

export OMPI_MCA_pml=ob1
export OMPI_MCA_mtl=^ofi
export OMPI_MCA_btl=self,vader,tcp


# ============================================================
# LAMMPS / INPUT FILES
# ============================================================

LMP=${LMP:-$(command -v lmp)}
LMP=$(realpath "$LMP")

# Parent configuration obtained from 3-DNA NPTxy equilibration
RST=restart_3dna_nptxy_parent.restart

# Generic umbrella LAMMPS input
LMPINPUT=umbrella_3dna_spd.lmp

# 2 ns at timestep = 1 fs
NSTEPS=2000000


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

test -f "$RST" || {
    echo "ERROR: missing restart file: $RST"
    exit 1
}

test -f "$LMPINPUT" || {
    echo "ERROR: missing LAMMPS input: $LMPINPUT"
    exit 1
}

test -f parameters_coeffs_bsc1_dna_spd_FIXED_fulltypes.inc || {
    echo "ERROR: missing parameter file"
    exit 1
}

test -f group.inc || {
    echo "ERROR: missing group.inc"
    exit 1
}


# ============================================================
# READ ALL COLVARS WINDOWS
# ============================================================

mapfile -t CVS < <(
    find colvars_windows_3dna -maxdepth 1 -type f -name 'colvars_r12_*_r13_*_th_*.in' | sort -V
)

NWINDOWS=${#CVS[@]}

echo "Number of colvars windows found: $NWINDOWS"

if [ "$NWINDOWS" -ne 150 ]; then
    echo "ERROR: expected 150 colvars files, found $NWINDOWS"
    exit 1
fi


# ============================================================
# CHECK ARRAY INDEX
# ============================================================

if [ "$SLURM_ARRAY_TASK_ID" -ge "$NWINDOWS" ]; then
    echo "ERROR: SLURM array index $SLURM_ARRAY_TASK_ID"
    echo "is outside available range for $NWINDOWS windows."
    exit 1
fi


# ============================================================
# CURRENT WINDOW
# ============================================================

CVFILE="${CVS[$SLURM_ARRAY_TASK_ID]}"

TAG=$(basename "$CVFILE" .in | sed 's/^colvars_//')

WDIR="win_${TAG}"


echo "============================================================"
echo "SLURM job ID     : $SLURM_JOB_ID"
echo "Array task ID    : $SLURM_ARRAY_TASK_ID"
echo "Window           : $TAG"
echo "Colvars file     : $CVFILE"
echo "Working dir      : $WDIR"
echo "Parent restart   : $RST"
echo "Number of steps  : $NSTEPS"
echo "============================================================"


# ============================================================
# CREATE WINDOW DIRECTORY
# ============================================================

mkdir -p "$WDIR"


# ============================================================
# COPY NECESSARY FILES
# ============================================================

cp "$LMPINPUT" "$WDIR"/
cp "$CVFILE" "$WDIR"/
cp "$RST" "$WDIR"/
cp parameters_coeffs_bsc1_dna_spd_FIXED_fulltypes.inc "$WDIR"/
cp group.inc "$WDIR"/


# ============================================================
# ENTER WINDOW DIRECTORY
# ============================================================

cd "$WDIR"


# ============================================================
# RUN LAMMPS
# ============================================================

srun --mpi=pmix -n 1 "$LMP" \
    -sf gpu -pk gpu 1 \
    -in "$LMPINPUT" \
    -var rst "$RST" \
    -var cvfile "$(basename "$CVFILE")" \
    -var nsteps "$NSTEPS" \
    > out.log 2>&1


echo "============================================================"
echo "Finished window: $TAG"
echo "============================================================"
