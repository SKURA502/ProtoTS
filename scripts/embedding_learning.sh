cd "$(dirname "$0")/.."

ROOT_DIR=$(pwd)

if [[ ":$PYTHONPATH:" != *":$ROOT_DIR:"* ]]; then
    export PYTHONPATH=$ROOT_DIR:$PYTHONPATH
fi

echo $PYTHONPATH

export CUDA_VISIBLE_DEVICES=3
python ./exp/embedding_learning.py \
    --dataset ./dataset/LOF/PC.csv \
    --epoch 5