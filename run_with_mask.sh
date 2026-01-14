# # #!/bin/bash

IMAGE_SIZE=256
PATCH_SIZE=64
BASE_SAVE_DIR="./results_patches"

# Define all 16 patches with GPU assignments
patches=(
    "0 0 0 64 0 64 0"      # row col top bottom left right gpu
    "0 1 1 64 64 128 0"
    "0 2 2 64 128 192 1"
    "0 3 3 64 192 256 1"
    "1 0 4 128 0 64 2"
    "1 1 5 128 64 128 2"
    "1 2 6 128 128 192 0"
    "1 3 7 128 192 256 0"
    "2 0 8 192 0 64 5"
    "2 1 9 192 64 128 5"
    "2 2 10 192 128 192 5"
    "2 3 11 192 192 256 5"
    "3 0 12 256 0 64 1"
    "3 1 13 256 64 128 1"
    "3 2 14 256 128 192 7"
    "3 3 15 256 192 256 7"
    "4 0 16 320 0 64 6"
    "4 1 17 320 64 128 6"
    "4 2 18 320 128 192 5"
    "4 3 19 320 192 256 5"
    "5 0 20 384 0 64 6"
    "5 1 21 384 64 128 6"
    "5 2 22 384 128 192 7"
    "5 3 23 384 192 256 7"
    "4 1 24 320 64 128 6"
    "4 2 25 320 128 192 5"
    "4 3 26 320 192 256 5"
    "5 0 27 384 0 64 6"
    "5 1 28 384 64 128 6"
    "5 2 29 384 128 192 7"
    "5 3 30 384 192 256 7"
)
for num_samples in $(seq 1 3); do
    for patch in "${patches[@]}"; do
        read -r row col top bottom left right gpu <<< "$patch"
        
        CUDA_VISIBLE_DEVICES=$gpu python3 sample_condition.py \
            --model_config=configs/model_config.yaml \
            --diffusion_config=configs/diffusion_config.yaml \
            --task_config=configs/inpainting_config.yaml \
            --save_dir="${BASE_SAVE_DIR}/superpixel_scar_${top}" \
            --seed ${num_samples} \
            --box_coords $top $bottom $left $right &

    done
    wait
done


echo "Done!"



# CUDA_VISIBLE_DEVICES=6 python3 sample_condition.py \
#     --model_config=configs/model_config.yaml \
#     --diffusion_config=configs/diffusion_config.yaml \
#     --task_config=configs/inpainting_config.yaml \
#     --save_dir="${BASE_SAVE_DIR}/baseline_scar" \
#     --seed 0\
#     --box_coords 0 1 0 1 &