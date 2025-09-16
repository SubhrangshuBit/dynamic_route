#!/bin/bash

# Define arrays for parameters
set_ids=("dr_regular" "dr_uwf" "fundus" "glaucoma" "bus" "mammo_calc" "mammo_mass")
dataset_modes=("DR_level" "DR_level" "disease_presence" "Glaucoma_suspect" "case_category" "pathology" "pathology")
architectures=("ViT-B/16") # "ViT-B/16" "ViT-B/32" "biomedclip" "pubmedclip"
tuners=("Adapt")
num_views=(1)
seeds_adapt=(0)

# Create base results directory if it doesn't exist
mkdir -p "./results/rough"

# Loop through each dataset configuration
for i in "${!set_ids[@]}"; do
    set_id="${set_ids[i]}"
    dataset_mode="${dataset_modes[i]}"
    
    # Create dataset specific results directory
    results_dir="./results/rough/${set_id}"
    mkdir -p "$results_dir"
    
    # Loop through architectures
    for arch in "${architectures[@]}"; do
        # Set pretrained argument based on architecture
        if [ "$arch" = "biomedclip" ]; then
            pretrained_arg="huggingface"
        else
            pretrained_arg="openai"
        fi

        # Loop through tuners
        for tuner in "${tuners[@]}"; do
            if [ "$tuner" = "Adapt" ]; then
                for seed in "${seeds_adapt[@]}"; do
                    for n_views in "${num_views[@]}"; do
                        echo "Running experiment:"
                        echo "Dataset: set_id=$set_id, dataset_mode=$dataset_mode"
                        echo "Model: arch=$arch, tuner=$tuner, pretrained=$pretrained_arg"
                        echo "Config: seed=$seed, num_views=$n_views"
                        
                        python run.py \
                            --ctx_init "a_photo_of_a" \
                            --set_id "$set_id" \
                            --dataset_mode "$dataset_mode" \
                            --arch "$arch" \
                            --tuner "$tuner" \
                            --pretrained "$pretrained_arg" \
                            --seed "$seed" \
                            --num_views "$n_views" \
                            --eval 0 \
                            --results_dir "$results_dir" \
                            --n_iters 1000

                        if [ $? -ne 0 ]; then
                            echo "Error: Failed to run experiment for $set_id"
                            exit 1
                        fi
                    done
                done
            else
                echo "Unrecognized tuner=$tuner"
                exit 1
            fi
        done
    done
done