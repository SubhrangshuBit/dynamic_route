module load miniconda
module load cuda/12.5
conda activate medpodgpt

# Run script
python3 run.py --ctx_init a_photo_of_a --set_id bus --dataset_mode case_category --arch ViT-B/16 --tuner Adapt --num_views 1 --seed 0 --eval 0 --params v o --position top3 --batch_size 64 --lr 2e-2 --n_iters 1000