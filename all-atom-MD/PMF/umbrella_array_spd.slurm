
#!/bin/bash

#SBATCH --job-name=dna_spd_umbrella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-40%8
#SBATCH --output=umbrella_%A_%a.out

# Add cluster-specific settings if required:
# SBATCH --partition=GPU_PARTITION
# SBATCH --account=PROJECT_ACCOUNT

set -euo pipefail

# Load the simulation environment
source ./setup_torch_env.sh

# GPU diagnostics
echo "HOSTNAME=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

nvidia-smi

python3 - <<'PY'
import os
import torch

print("CUDA_VISIBLE_DEVICES:",
      os.environ.get("CUDA_VISIBLE_DEVICES"))
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
PY

# OpenMP settings
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_PROC_BIND=spread
export OMP_PLACES=cores

# MPI settings
export OMPI_MCA_pml=ob1
export OMPI_MCA_mtl=^ofi
export OMPI_MCA_btl=self,vader,tcp

# Simulation parameters
LMP=$(command -v lmp)
RST=merge_amber_2dna_spd_move.restart
INPUT=umbrella_dna_spd.lmp
PARAMS=parameters_coeffs_bsc1_dna_spd_FIXED_fulltypes.inc
NSTEPS=2000000

# Generate the umbrella window centers: 20-40 Angstrom
mapfile -t CENTERS < <(LC_ALL=C seq 20.0 0.5 40.0)

# Check array index
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#CENTERS[@]}" ]; then
    echo "ERROR: Array index out of range."
    exit 1
fi

# Select the umbrella window
TAG="${CENTERS[$SLURM_ARRAY_TASK_ID]}"
CVFILE="colvars_windows/colvars_${TAG}.in"
WDIR="win_${TAG}"

echo "Running window: $TAG"
echo "Using Colvars file: $CVFILE"
echo "Working directory: $WDIR"

# Verify required input files
for FILE in "$INPUT" "$CVFILE" "$RST" "$PARAMS" group.inc; do
    if [ ! -f "$FILE" ]; then
        echo "ERROR: Missing input file: $FILE"
        exit 1
    fi
done

# Prepare the working directory
mkdir -p "$WDIR"

cp "$INPUT" "$WDIR"/
cp "$CVFILE" "$WDIR"/
cp "$RST" "$WDIR"/
cp "$PARAMS" "$WDIR"/
cp group.inc "$WDIR"/

cd "$WDIR"

# Run LAMMPS
srun --mpi=pmix -n 1 "$LMP" \
    -sf gpu -pk gpu 1 \
    -in "$INPUT" \
    -var rst "$RST" \
    -var cvfile "$(basename "$CVFILE")" \
    -var nsteps "$NSTEPS" \
    > out.log 2>&1

echo "Umbrella window $TAG completed successfully."

