#!/bin/bash

# Define arrays for parameters
set_ids=("dr_regular" "dr_uwf" "fundus" "glaucoma" "bus" "mammo_calc" "mammo_mass")
dataset_modes=("DR_level" "DR_level" "disease_presence" "Glaucoma_suspect" "case_category" "pathology" "pathology")
architectures=("ViT-B/16" "ViT-B/32" "biomedclip" "pubmedclip")
tuners=("Adapt") #"Zero" "ZeroShot" 
seeds_zero=(0 1 2)
seeds_adapt=(0 1 2)
seeds_zeroshot=(0)

# Loop through each dataset configuration
for i in "${!set_ids[@]}"; do
    set_id="${set_ids[i]}"
    dataset_mode="${dataset_modes[i]}"
    
    # Loop through architectures
    for arch in "${architectures[@]}"; do
        # Set pretrained argument based on architecture
        if [ "$arch" = "biomedclip" ]; then
            pretrained_arg="huggingface"
        else
            pretrained_arg="openai"
        fi

        # Loop through tuner types
        for tuner in "${tuners[@]}"; do
            # Set seeds based on tuner type
            if [ "$tuner" = "Zero" ]; then
                seeds=("${seeds_zero[@]}")
            elif [ "$tuner" = "Adapt" ]; then
                seeds=("${seeds_adapt[@]}")
            else
                seeds=("${seeds_zeroshot[@]}")
            fi
            
            # Loop through seeds
            for seed in "${seeds[@]}"; do
                echo "Running: set_id=$set_id, dataset_mode=$dataset_mode, arch=$arch, tuner=$tuner, seed=$seed"
                python run.py \
                    --ctx_init "a_photo_of_a" \
                    --set_id "$set_id" \
                    --dataset_mode "$dataset_mode" \
                    --arch "$arch" \
                    --tuner "$tuner" \
                    --seed "$seed" \
                    --pretrained "$pretrained_arg" \
                    --results_dir "./checkpoints" \
                    --eval 0 \
                    # --route 1
            done
        done
    done
done