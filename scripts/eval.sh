#!/bin/bash

# Define arrays for parameters
set_ids=("dr_regular" "dr_uwf" "fundus" "glaucoma" "bus"  "mammo_calc" "mammo_mass") # 
dataset_modes=("DR_level" "DR_level" "disease_presence" "Glaucoma_suspect" "case_category" "pathology" "pathology") # 
architectures=("ViT-B/16") # "ViT-B/16" "ViT-B/32" "biomedclip" "pubmedclip"
tuners=("Adapt") # "Zero"
routers=(oneshot) # "uniform" "arrow" "ot" "oneshot"
num_views=(1) # 1 2 4 8 16 32
seeds_adapt=(0 1 2)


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
            for n_views in "${num_views[@]}"; do
                # If Adapt, loop through routers
                if [ "$tuner" = "Adapt" ]; then
                    for router in "${routers[@]}"; do
                        for seed in "${seeds[@]}"; do
                            echo "Running experiment:"
                            echo "Dataset: set_id=$set_id, dataset_mode=$dataset_mode"
                            echo "Model: arch=$arch, tuner=$tuner, pretrained=$pretrained_arg"
                            echo "Config: seed=$seed, num_views=$n_views, router: $router"
                            python run.py \
                                --ctx_init "a_photo_of_a" \
                                --set_id "$set_id" \
                                --dataset_mode "$dataset_mode" \
                                --arch "$arch" \
                                --tuner "$tuner" \
                                --pretrained "$pretrained_arg" \
                                --seed "$seed" \
                                --eval 1 \
                                --route 0 \
                                --routing_strategy "$router" \
                                --num_views "$n_views" \
                                --results_dir "./results/$tuner/$router/domain_loss/"
                        done
                    done
                else
                    for seed in "${seeds[@]}"; do
                        echo "Running: set_id=$set_id, dataset_mode=$dataset_mode, arch=$arch, tuner=$tuner, seed=$seed, num_views=$n_views"
                        python run.py \
                            --ctx_init "a_photo_of_a" \
                            --set_id "$set_id" \
                            --dataset_mode "$dataset_mode" \
                            --arch "$arch" \
                            --tuner "$tuner" \
                            --pretrained "$pretrained_arg" \
                            --seed "$seed" \
                            --eval 1 \
                            --num_views "$n_views" \
                            --results_dir "./results/$tuner"
                    done
                fi
            done
        done
    done
done
# python3 run.py --ctx_init a_photo_of_a --set_id dr_regular --dataset_mode DR_level --arch ViT-B/16 --tuner Adapt --seed 0 --eval 1 --route 1 --routing_strategy arrow --num_views 1