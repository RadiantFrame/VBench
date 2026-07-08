# Define the full dimension list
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
videos_path='./sampled_videos/FastVideo-FastWan2.2-TI2V-5B-FullAttn'

DEFAULT_GPUS=8
REAL_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
GPUS=$((REAL_GPUS < DEFAULT_GPUS ? REAL_GPUS : DEFAULT_GPUS))

echo "Using $GPUS GPUs"

# Loop over each dimension
for dimension in "${dimensions[@]}"; do
    echo "===== $dimension ====="

    torchrun --nproc_per_node=${GPUS} --standalone \
        evaluate.py \
        --videos_path "$videos_path" \
        --dimension "$dimension" \
        --output_path ./evaluation_results/FastVideo-FastWan2.2-TI2V-5B-FullAttn
done
