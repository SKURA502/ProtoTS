cd "$(dirname "$0")/.."

ROOT_DIR=$(pwd)

if [[ ":$PYTHONPATH:" != *":$ROOT_DIR:"* ]]; then
    export PYTHONPATH=$ROOT_DIR:$PYTHONPATH
fi

echo $PYTHONPATH

export CUDA_VISIBLE_DEVICES=4
nohup python ./exp/embedding_learning.py \
    --dataset ./dataset/LOF/PC.csv \
    --epoch 40 \
    > log/output_embedding.log 2>&1 &