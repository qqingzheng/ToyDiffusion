torchrun \
    --nproc_per_node=1 \
    --nnodes=1 \
    --master_addr="localhost" \
    --master_port=12345 \
    train_ddp_gm.py \
    --epochs 100 --batch_size 64 \
    --hidden_dim 128 \
    --T 100 \
    --lr 1e-4
