#!/bin/bash
#SBATCH --job-name=filesystem-check
#SBATCH --partition=klab1
#SBATCH --nodelist=kasailab-node04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=logs/mast3r_%j.out
#SBATCH --error=logs/mast3r_%j.err

echo "===== Job Information ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo

echo "===== GPU Information ====="
nvidia-smi
echo

echo "===== Environment Information ====="
echo "HOME=$HOME"
echo "PATH=$PATH"
echo "USER=$USER"
echo

echo "===== Python / Conda Command ====="
command -v python || true
python --version 2>&1 || true
command -v conda || true
echo

echo "===== Filesystem Check ====="

echo "--- Current Directory ---"
pwd
echo

echo "--- /home ---"
ls -ld /home 2>&1 || true
ls -la /home 2>&1 || true
echo

echo "--- /home/umemura ---"
ls -ld /home/umemura 2>&1 || true
echo

echo "--- Miniconda ---"
ls -ld /home/umemura/miniconda3 2>&1 || true
ls -ld /home/umemura/miniconda3/envs/mast3r 2>&1 || true
echo

echo "--- /exps ---"
ls -ld /exps 2>&1 || true
ls -la /exps 2>&1 || true
echo

echo "--- /exps/umemura ---"
ls -ld /exps/umemura 2>&1 || true
echo

echo "--- MASt3R Project ---"
ls -ld /exps/umemura/mast3r 2>&1 || true
ls -la /exps/umemura/mast3r 2>&1 || true
echo

echo "===== Mount Information ====="
mount | grep -E ' /home | /exps ' || true
echo

echo "===== Disk Information ====="
df -h /home 2>&1 || true
df -h /exps 2>&1 || true
echo

echo "===== Test Completed ====="
