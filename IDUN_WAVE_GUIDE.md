# Running Wave Mode on Idun HPC Cluster

This guide explains how to run the robot waving simulation on NTNU's Idun HPC cluster.

## Prerequisites

1. **Idun Account**: Ensure you have access to Idun (https://www.hpc.ntnu.no/)
2. **Project Directory**: Your code should be in your project directory on Idun
3. **Dependencies**: The required Python packages (JAX, ksim, mujoco, etc.)

## Quick Start

### 1. Upload Your Code to Idun

```bash
# From your local machine
scp -r ksim-zertoth/ username@idun.hpc.ntnu.no:/cluster/work/username/
```

Or use Git:
```bash
# SSH into Idun
ssh username@idun.hpc.ntnu.no

# Navigate to your work directory
cd /cluster/work/$USER/

# Clone the repository
git clone https://github.com/VoldyTs/ksim-zertoth.git
cd ksim-zertoth
```

### 2. Submit the SLURM Job

```bash
# Submit the wave mode job
sbatch run_wave_idun.slurm

# Check job status
squeue -u $USER

# View output (after job starts)
tail -f slurm-<job_id>.out
```

### 3. Monitor Results

```bash
# Check job status
squeue -u $USER

# View live output
tail -f slurm-*.out

# Cancel job if needed
scancel <job_id>
```

## Configuration Options

### Wave Mode Parameters

Edit the `run_wave_idun.slurm` file or pass parameters via environment variables:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `wave_mode` | `True` | Enable/disable wave mode |
| `wave_joint_name` | `"right_shoulder_yaw"` | Joint to oscillate |
| `wave_amplitude_deg` | `20.0` | Wave amplitude in degrees |
| `wave_frequency_hz` | `1.0` | Wave frequency (Hz) |
| `num_envs` | `64` | Number of parallel environments |
| `robot` | `"zeroth"` | Robot type (`"zeroth"` or `"zbot"`) |

### Available Joints for Waving

**Zeroth Robot (16 joints):**
- **Arms:** `right_shoulder_pitch`, `right_shoulder_yaw`, `right_elbow_yaw`, `left_shoulder_pitch`, `left_shoulder_yaw`, `left_elbow_yaw`
- **Legs:** `right_hip_pitch`, `right_hip_yaw`, `right_hip_roll`, `right_knee_pitch`, `right_ankle_pitch`, `left_hip_pitch`, `left_hip_yaw`, `left_hip_roll`, `left_knee_pitch`, `left_ankle_pitch`

**ZBot Robot (20 joints):**
- Additional gripper and ankle roll joints

### Example: Different Wave Configurations

#### Slow, Large Wave
```python
wave_amplitude_deg=35.0
wave_frequency_hz=0.5
```

#### Fast, Small Wave
```python
wave_amplitude_deg=10.0
wave_frequency_hz=2.0
```

#### Left Arm Wave
```python
wave_joint_name="left_shoulder_pitch"
wave_amplitude_deg=25.0
```

## SLURM Resource Configuration

The default SLURM script (`run_wave_idun.slurm`) uses:
- **Partition**: `GPUQ` (GPU queue)
- **GPU**: 1x NVIDIA A100 (40GB)
- **CPU**: 8 cores
- **Memory**: 32GB
- **Time**: 4 hours
- **Account**: Your project account (must be specified)

### Adjusting Resources

For longer runs:
```bash
#SBATCH --time=12:00:00
```

For more environments (needs more memory):
```bash
#SBATCH --mem=64G
```

For CPU-only (slower):
```bash
#SBATCH --partition=CPUQ
# Remove GPU line
```

## Output Files

After running, you'll find:
- `slurm-<job_id>.out` - Console output
- `checkpoints/` - Model checkpoints (if training)
- `renders/` - Video renders (if enabled)
- `logs/` - TensorBoard logs

## Troubleshooting

### Job Pending Forever
```bash
# Check your account balance
cost -u $USER

# View detailed job info
scontrol show job <job_id>
```

### Out of Memory
- Reduce `num_envs` in the config
- Request more memory in SLURM script
- Use gradient accumulation

### GPU Not Available
```bash
# Check GPU availability
sinfo -p GPUQ -o "%n %G %C %m"

# Try different GPU types
#SBATCH --gres=gpu:v100:1  # Instead of A100
```

### Module Load Errors
```bash
# List available modules
module avail

# Check currently loaded modules
module list
```

### Python Package Issues
```bash
# Verify virtual environment
which python
python --version

# Reinstall packages
pip install --upgrade -r requirements.txt
```

## Advanced Usage

### Interactive Session (for debugging)

```bash
# Request interactive GPU session
srun --partition=GPUQ --gres=gpu:1 --mem=16G --time=01:00:00 --pty bash

# Activate environment
source venv1/bin/activate

# Run directly
python train.py
```

### Monitoring GPU Usage

```bash
# In your job, add to the script
nvidia-smi

# Or monitor in real-time during interactive session
watch -n 1 nvidia-smi
```

### Parameter Sweep

Create multiple SLURM jobs with different wave parameters:

```bash
# submit_wave_sweep.sh
for amplitude in 10 20 30 40; do
    for frequency in 0.5 1.0 1.5 2.0; do
        sbatch --export=WAVE_AMP=$amplitude,WAVE_FREQ=$frequency run_wave_idun.slurm
    done
done
```

## Contact & Support

- **Idun Documentation**: https://www.hpc.ntnu.no/idun/
- **Idun Support**: hpc-support@ntnu.no
- **SLURM Documentation**: https://slurm.schedmd.com/

## Tips for Efficient Usage

1. **Test Locally First**: Debug on your local machine before submitting to Idun
2. **Start Small**: Use shorter time limits and fewer environments for initial tests
3. **Use Arrays**: For parameter sweeps, use SLURM job arrays instead of individual jobs
4. **Check Quota**: Monitor your disk quota regularly (`dusage`)
5. **Clean Up**: Delete old checkpoints and logs to save space
