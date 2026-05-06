#!/bin/bash
#SBATCH --job-name=B2_Setup_Run
#SBATCH --partition=ihub
#SBATCH --account=neuro
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/pipeline_%j.out
#SBATCH --error=logs/pipeline_%j.err

cd /home2/narasimha.pai/Team-4

# 1. Create venv if it doesn't have the 'activate' script yet
if [ ! -f "b2_env/bin/activate" ]; then
    python3 -m venv b2_env
fi

# 2. Activate it
source b2_env/bin/activate

# 3. Install requirements (Compute nodes have more RAM, so no MemoryError)
# We use --no-cache-dir to save space and avoid memory buffering
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir numpy pandas torch transformers tqdm mne scipy accelerate bitsandbytes scikit-learn matplotlib
