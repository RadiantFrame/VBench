# Missing dimensions to evaluate (crashed due to pkg_resources error)
dimensions=(
    "subject_consistency"
    "background_consistency"
    "aesthetic_quality"
    "imaging_quality"
    "object_class"
    "multiple_objects"
    "color"
    "spatial_relationship"
    "scene"
    "temporal_style"
    "overall_consistency"
    "human_action"
    "temporal_flickering"
    "motion_smoothness"
    "dynamic_degree"
    "appearance_style")

# All dimensions share the same flat video directory
videos_path='./sampled_videos/Wan2.2-T2V-A14B-w-prompt-extend'

DEFAULT_GPUS=8
REAL_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
GPUS=$((REAL_GPUS < DEFAULT_GPUS ? REAL_GPUS : DEFAULT_GPUS))

echo "Using $GPUS GPUs"

# Dimensions that use detectron2 (GRiT model) need CUDA_LAUNCH_BLOCKING=1
# to avoid SIGILL on Blackwell GPUs due to custom CUDA kernel incompatibility
detectron2_dims=("object_class" "spatial_relationship")

# Convert to associative array for fast lookup by inline pattern
function join_by { local IFS="|"; echo "$*"; }
detectron2_pattern=$(join_by "${detectron2_dims[@]}")

# Loop over each dimension
for dimension in "${dimensions[@]}"; do
    echo "===== $dimension ====="

    if [[ "$dimension" =~ ^($detectron2_pattern)$ ]]; then
        export CUDA_LAUNCH_BLOCKING=1
    else
        unset CUDA_LAUNCH_BLOCKING
    fi

    torchrun --nproc_per_node=${GPUS} --standalone \
        evaluate.py \
        --videos_path "$videos_path" \
        --dimension "$dimension" \
        --output_path ./evaluation_results/Wan2.2-T2V-A14B-w-prompt-extend-bak2
done
