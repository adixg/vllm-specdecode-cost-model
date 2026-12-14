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

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/scratch/conda-envs/trtllm"

export HF_HOME="${HF_HOME:-$HOME/scratch/hf}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# FlashInfer JIT-compiles kernels (e.g. rope) at warmup with nvcc. The conda
# cuda-nvcc activation points nvcc at conda's g++, which cannot find cc1plus
# on PACE, so use the Spack GCC 12.3 host compiler instead.
G=/usr/local/pace-apps/spack/packages/linux-rhel9-x86_64_v3/gcc-11.3.1/gcc-12.3.0-ukkkutsxfl5kpnnaxflpkq2jtliwthfz/bin
export PATH="$G:$PATH"
export CC="$G/gcc" CXX="$G/g++" NVCC_CCBIN="$G/g++"
export NVCC_PREPEND_FLAGS="-ccbin $G/g++" NVCC_APPEND_FLAGS=""
export CUDA_HOME="$CONDA_PREFIX"
# FlashInfer links with -L$CUDA_HOME/lib64; conda keeps CUDA libs in lib/ and targets/.
export LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/stubs:$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/targets/x86_64-linux/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"

nvidia-smi
python -c "import tensorrt_llm, torch; print('TRT-LLM', tensorrt_llm.__version__, 'torch', torch.__version__, torch.version.cuda)"
mkdir -p results

# Load models from plain local folders rather than the shared HF hub cache, whose
# snapshot index has broken twice. Fetch once on a login node with:
#   hf download Qwen/Qwen3-4B --local-dir $HOME/scratch/models/Qwen3-4B
#   hf download deepseek-ai/dspark_qwen3_4b_block7 --local-dir $HOME/scratch/models/dspark_qwen3_4b_block7
MODELS="$HOME/scratch/models"
TARGET="${TARGET:-$MODELS/Qwen3-4B}"
DRAFT="${DRAFT:-$MODELS/dspark_qwen3_4b_block7}"
for d in "$TARGET" "$DRAFT"; do
    [ -f "$d/config.json" ] || { echo "missing model folder: $d"; exit 1; }
done

CFG="results/cfg_${SLURM_JOB_ID}.yaml"
sed "s|^\( *speculative_model:\).*|\1 $DRAFT|" trtllm/qwen3_4b_dspark.yaml > "$CFG"
grep speculative_model "$CFG"
TABLE="results/trtllm_costs_${SLURM_JOB_ID}.json"

echo "=== 1. DSpark, confidence scheduling off"
python -u trtllm/trtllm_smoke.py --model "$TARGET" --config "$CFG"

echo "=== 2. Profile the cost table (stock --prompt-len 64)"
python -u -m tensorrt_llm.tools.dspark_profile_costs \
    --model "$TARGET" --config "$CFG" --k 7 --output "$TABLE"

echo "=== 3. DSpark, confidence scheduling on"
python -u trtllm/trtllm_smoke.py --model "$TARGET" --config "$CFG" --cost-table "$TABLE"
