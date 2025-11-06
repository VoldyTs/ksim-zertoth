# Quick Reference: Wave Mode on Idun

## 🚀 Quick Start (3 Steps)

```bash
# 1. Upload to Idun
scp -r ksim-zertoth/ username@idun.hpc.ntnu.no:/cluster/work/username/

# 2. SSH and submit
ssh username@idun.hpc.ntnu.no
cd /cluster/work/$USER/ksim-zertoth
sbatch run_wave_idun.slurm

# 3. Monitor
tail -f slurm-*.out
```

## ⚙️ Before First Run

```bash
# IMPORTANT: Edit run_wave_idun.slurm line 19
#SBATCH --account=YOUR_PROJECT
# Change to your actual project account (e.g., ie-idi, nt-fac)

# Find your account:
cost -u $USER
```

## 🎛️ Customize Wave Parameters

```bash
# Submit with custom parameters
sbatch --export=WAVE_JOINT=left_shoulder_pitch,WAVE_AMP=30,WAVE_FREQ=1.5 run_wave_idun.slurm

# Or edit the SLURM file directly (lines 31-34)
```

## 📊 Common Commands

```bash
# Check job status
squeue -u $USER

# View output in real-time
tail -f slurm-<jobid>.out

# Cancel job
scancel <jobid>

# Check account balance
cost -u $USER

# Check disk usage
dusage
```

## 🔧 Available Wave Joints

**Arms (recommended for waving):**
- `right_shoulder_yaw` ← Default, natural wave
- `right_shoulder_pitch` ← Up/down motion
- `left_shoulder_yaw`
- `left_elbow_yaw`

**Legs (for testing):**
- `right_hip_pitch`
- `left_knee_pitch`

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| Job pending forever | Check account: `cost -u $USER` |
| Out of memory | Reduce NUM_ENVS in line 36 |
| GPU not available | Change partition to CPUQ (line 15) |
| Module errors | Check: `module avail Python` |

## 📁 Output Files

- `slurm-<jobid>.out` - Console output
- `slurm-<jobid>.err` - Error messages
- `checkpoints/` - Model checkpoints
- `renders/` - Video outputs

## 💡 Pro Tips

1. **Test first**: Use `--time=00:30:00` for initial tests
2. **Monitor GPU**: Run `nvidia-smi` in your output
3. **Save quota**: Clean old checkpoints regularly
4. **Interactive debug**: Use `srun --pty bash` for testing

## 📞 Getting Help

- Idun support: hpc-support@ntnu.no
- Documentation: https://www.hpc.ntnu.no/idun/
- Check status: https://www.hpc.ntnu.no/idun-status/
