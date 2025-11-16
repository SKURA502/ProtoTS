cd "$(dirname "$0")/.."

ROOT_DIR=$(pwd)

if [[ ":$PYTHONPATH:" != *":$ROOT_DIR:"* ]]; then
    export PYTHONPATH=$ROOT_DIR:$PYTHONPATH
fi

echo $PYTHONPATH

export CUDA_VISIBLE_DEVICES=4
nohup python ./exp/prototype_learning.py \
    --dataset ./dataset/LOF/PC.csv \
    --epoch 100 \
    --prototype_num 12 \
    --prototype_layer_num 2 \
    --prototype_split_num 3 \
    --pretrain_checkpoint /home/u2025001222/private/ProtoTS/checkpoint/embedding_learning/PC_OL96_IL384_L2_D0.3_EMB128_BDP0.1.pth \
    --init_weight /home/u2025001222/private/ProtoTS/checkpoint/init_weight/PC_12 \
    > log/output.log 2>&1 &