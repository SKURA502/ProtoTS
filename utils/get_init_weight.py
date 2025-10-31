import sys
sys.path.append('.')

import os
import torch
import argparse
from sklearn.cluster import KMeans
from dataloader.dataloader import LOF_Dataset

def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def prepare_device():
    if torch.cuda.is_available():
        os.environ['device'] = 'cuda'
    else:
        os.environ['device'] = 'cpu'
    return os.environ['device']

class Config:
    output_length = 96
    input_length = 96 * 4
    length = output_length + input_length
    input_dim = 23
    output_dim = 1
    seed = 0


def cluster(dataset, n_clusters: int):
    load = []
    exclude_indices = {17727, 47679, 47775, 47871, 47967, 48063,
                       48159, 48255, 48351, 48447, 66303}

    with torch.no_grad():
        for i in range(63, len(dataset), 96):
            if i in exclude_indices:
                continue
            _, ans = dataset[i]
            ans = (ans - ans.mean()) / ans.std()
            load.append(ans.reshape(96).tolist())

    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(load)
    return torch.tensor(kmeans.cluster_centers_)

def main():
    setup_seed(Config.seed)
    prepare_device()

    parser = argparse.ArgumentParser(description="Cluster load patterns using KMeans.")
    parser.add_argument('--dataset', type=str, required=True, help="Path to dataset file.")
    parser.add_argument('--prototype_num', type=int, default=12, help='Number of root prototypes')
    args = parser.parse_args()

    dataset = LOF_Dataset(Config.length, Config.output_length, 'train',
                     Config.input_dim, args.dataset)

    centers = cluster(dataset, n_clusters=args.prototype_num)
    
    torch.save(centers, f'./checkpoint/init_weight/{os.path.splitext(os.path.basename(args.dataset))[0]}_{args.prototype_num}')
    print(f"Saved {args.prototype_num} cluster centers to './checkpoint/init_weight/{os.path.splitext(os.path.basename(args.dataset))[0]}_{args.prototype_num}'.")

if __name__ == "__main__":
    main()
