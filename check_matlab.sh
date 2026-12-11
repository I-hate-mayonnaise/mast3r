#!/bin/bash
#SBATCH --job-name=check-matlab
#SBATCH --output=logs/check_matlab_%j.out
#SBATCH --error=logs/check_matlab_%j.err

echo "===== MATLAB Environment Check ====="

echo ""
echo "[1] MATLAB command location"
if command -v matlab >/dev/null 2>&1; then
    which matlab
else
    echo "MATLAB command not found in PATH"
fi

echo ""
echo "[2] MATLAB version"
if command -v matlab >/dev/null 2>&1; then
    matlab -batch "disp(version)" 2>&1
else
    echo "Cannot check version: MATLAB not found"
fi

echo ""
echo "[3] Environment variables"
echo "MATLAB=$MATLAB"
echo "PATH=$PATH"

echo ""
echo "[4] Common installation directories"
for dir in /usr/local/MATLAB /opt/MATLAB /usr/local/matlab; do
    if [ -d "$dir" ]; then
        echo "Found: $dir"
        ls "$dir"
    fi
done

echo ""
echo "===== Check Completed ====="
