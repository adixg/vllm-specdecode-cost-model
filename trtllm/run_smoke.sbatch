#!/bin/bash
# Feasibility check on one H100: (1) DSpark without confidence scheduling,
# (2) profile a DSpark cost table with the stock 64-token prompts,
# (3) DSpark with confidence scheduling using that table.
#SBATCH --job-name=trtllm-smoke
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/scratch/conda-envs/trtllm"

export HF_HOME="${HF_HOME:-$HOME/scratch/hf}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

nvidia-smi
python -c "import tensorrt_llm, torch; print('TRT-LLM', tensorrt_llm.__version__, 'torch', torch.__version__, torch.version.cuda)"
mkdir -p results

CFG=trtllm/qwen3_4b_dspark.yaml
TABLE="results/trtllm_costs_${SLURM_JOB_ID}.json"

echo "=== 1. DSpark, confidence scheduling off"
python -u trtllm/trtllm_smoke.py --config "$CFG"

echo "=== 2. Profile the cost table (stock --prompt-len 64)"
python -u -m tensorrt_llm.tools.dspark_profile_costs \
    --model Qwen/Qwen3-4B --config "$CFG" --k 7 --output "$TABLE"

echo "=== 3. DSpark, confidence scheduling on"
python -u trtllm/trtllm_smoke.py --config "$CFG" --cost-table "$TABLE"
