#!/bin/sh
#SBATCH --account=studiegrupper-cogito
#SBATCH --job-name="robot-wave-mode"
#SBATCH --time=24:00:00
#SBATCH --partition=GPUQ
#SBATCH --gres=gpu:1
#SBATCH --mem=40GB
#SBATCH --nodes=1
#SBATCH --constraint="(a100|h100|h200)&(gpu40g|gpu80g)"
#SBATCH --output=slurm_outputs/wave_output.txt
#SBATCH --error=slurm_outputs/wave_error.txt
#SBATCH --mail-user=volodymt@stud.ntnu.no
#SBATCH --mail-type=ALL

WORKDIR=${SLURM_SUBMIT_DIR}
cd ${WORKDIR}
echo "=============================================="
echo "Robot Wave Mode - Idun HPC"
echo "=============================================="
echo "Running from directory: $SLURM_SUBMIT_DIR"
echo "Job name: $SLURM_JOB_NAME"
echo "Job ID: $SLURM_JOB_ID"
echo "Node(s): $SLURM_JOB_NODELIST"
echo "Start time: $(date)"
echo "=============================================="

# Create output directory if it doesn't exist
mkdir -p slurm_outputs

# Wave mode configuration (can be overridden with --export when submitting)
WAVE_MODE="${WAVE_MODE:-True}"
WAVE_JOINT="${WAVE_JOINT:-right_shoulder_yaw}"
WAVE_AMP="${WAVE_AMP:-20.0}"
WAVE_FREQ="${WAVE_FREQ:-1.0}"

# Robot configuration
ROBOT_TYPE="${ROBOT_TYPE:-zeroth}"  # "zeroth" or "zbot"
NUM_ENVS="${NUM_ENVS:-64}"          # Number of parallel environments
BATCH_SIZE="${BATCH_SIZE:-8}"
ROLLOUT_LENGTH="${ROLLOUT_LENGTH:-8.0}"

# Simulation parameters
DT="${DT:-0.001}"
CTRL_DT="${CTRL_DT:-0.02}"

# Training parameters (mostly unused in wave mode but required)
LEARNING_RATE="${LEARNING_RATE:-1e-3}"
NUM_PASSES="${NUM_PASSES:-4}"

# Path to your conda env (change if needed)
ENV_PATH="${ENV_PATH:-/cluster/work/$USER/ksim-zertoth/ksim-env/}"

module purge
module load Anaconda3/2024.02-1

# Create conda environment if it doesn't exist
if [ ! -d "$ENV_PATH" ]; then
    echo "Creating conda environment at: $ENV_PATH"
    conda create -y --prefix ${ENV_PATH} python=3.11
fi

# Activate environment
echo "Activating conda environment: $ENV_PATH"
source activate ${ENV_PATH}

# Install dependencies
echo "Installing dependencies..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
fi
pip install 'jax[cuda12]'  # If using GPU machine, install JAX CUDA libraries

echo "Installed dependencies:"
pip freeze

# Verify GPU backend
echo "Checking JAX backend:"
python -c "import jax; print('JAX backend:', jax.default_backend()); print('JAX devices:', jax.devices())"

# Set MuJoCo to use headless rendering backend (osmesa)
export MUJOCO_GL=osmesa
echo "Set MUJOCO_GL=osmesa for headless rendering"

# Set CUDA environment variables
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8

# JAX configuration
export JAX_ENABLE_X64=True

echo "=============================================="
echo "Configuration:"
echo "=============================================="
echo "Wave Mode Settings:"
echo "  wave_mode:          $WAVE_MODE"
echo "  wave_joint:         $WAVE_JOINT"
echo "  wave_amplitude:     $WAVE_AMP degrees"
echo "  wave_frequency:     $WAVE_FREQ Hz"
echo ""
echo "Robot Settings:"
echo "  robot:              $ROBOT_TYPE"
echo "  num_envs:           $NUM_ENVS"
echo "  batch_size:         $BATCH_SIZE"
echo "  rollout_length:     $ROLLOUT_LENGTH seconds"
echo ""
echo "Simulation Settings:"
echo "  dt:                 $DT"
echo "  ctrl_dt:            $CTRL_DT"
echo "=============================================="

# Create a temporary Python script with wave mode enabled
cat > run_wave_temp.py << 'PYTHON_SCRIPT_EOF'
"""Temporary script to run wave mode with SLURM environment variables."""
import os
import sys

# Get configuration from environment variables
wave_mode = os.getenv('WAVE_MODE', 'True').lower() == 'true'
wave_joint = os.getenv('WAVE_JOINT', 'right_shoulder_yaw')
wave_amp = float(os.getenv('WAVE_AMP', '20.0'))
wave_freq = float(os.getenv('WAVE_FREQ', '1.0'))
robot_type = os.getenv('ROBOT_TYPE', 'zeroth')
num_envs = int(os.getenv('NUM_ENVS', '64'))
batch_size = int(os.getenv('BATCH_SIZE', '8'))
rollout_length = float(os.getenv('ROLLOUT_LENGTH', '8.0'))
dt = float(os.getenv('DT', '0.001'))
ctrl_dt = float(os.getenv('CTRL_DT', '0.02'))
learning_rate = float(os.getenv('LEARNING_RATE', '1e-3'))
num_passes = int(os.getenv('NUM_PASSES', '4'))

# Import the task
from train import ZbotWalkingTask, ZbotWalkingTaskConfig

print(f"\n{'='*60}")
print("Starting Robot Wave Mode")
print(f"{'='*60}")
print(f"Wave enabled: {wave_mode}")
print(f"Joint: {wave_joint}")
print(f"Amplitude: {wave_amp}°")
print(f"Frequency: {wave_freq} Hz")
print(f"Robot: {robot_type}")
print(f"{'='*60}\n")

# Launch with wave mode enabled
ZbotWalkingTask.launch(
    ZbotWalkingTaskConfig(
        # Training parameters
        num_envs=num_envs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_passes=num_passes,
        rollout_length_seconds=rollout_length,
        
        # Simulation parameters
        dt=dt,
        ctrl_dt=ctrl_dt,
        iterations=8,
        ls_iterations=8,
        
        # Robot selection
        robot=robot_type,
        
        # Wave mode configuration
        wave_mode=wave_mode,
        wave_joint_name=wave_joint,
        wave_amplitude_deg=wave_amp,
        wave_frequency_hz=wave_freq,
        
        # Checkpointing
        save_every_n_seconds=300,  # Save every 5 minutes
        valid_every_n_steps=10,
        
        # Rendering
        render_azimuth=145.0,
        
        # Action latency
        action_latency_range=(0.003, 0.03),
    ),
)
PYTHON_SCRIPT_EOF

echo "Starting simulation..."
echo "Working directory: $(pwd)"
echo "GPU status:"
nvidia-smi || echo "nvidia-smi not available"
echo "=============================================="

# Export environment variables for the Python script
export WAVE_MODE WAVE_JOINT WAVE_AMP WAVE_FREQ
export ROBOT_TYPE NUM_ENVS BATCH_SIZE ROLLOUT_LENGTH
export DT CTRL_DT LEARNING_RATE NUM_PASSES

# Run training with wave mode
python run_wave_temp.py

# Capture exit code
EXIT_CODE=$?

echo "=============================================="
echo "Job completed with exit code: $EXIT_CODE"
echo "End time: $(date)"

# Show GPU utilization summary (if available)
if command -v nvidia-smi &> /dev/null; then
    echo "Final GPU status:"
    nvidia-smi
fi

# Clean up temporary script
rm -f run_wave_temp.py

conda deactivate

echo "Job finished"
