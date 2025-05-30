import sys
sys.path.append('.')
import pandas as pd
from torch.utils import data
import torch
import re
import torch.nn as nn
from torch.utils.data import DataLoader
import math
from torch.optim.lr_scheduler import LambdaLR
import matplotlib.pyplot as plt
from tqdm import tqdm,trange
import matplotlib
from datetime import datetime
import copy
import numpy as np
import random
import os
from sklearn.cluster import KMeans
import argparse
from dataloader.dataloader import MyData



def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     torch.backends.cudnn.deterministic = True
setup_seed(0)


output_length=96
input_length=96*4
length=output_length+input_length

input_dim=23
output_dim=1


device=''
if torch.cuda.is_available():
    os.environ['device'] = 'cuda'
else:
    os.environ['device'] = 'cpu'


parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, required=True)
args = parser.parse_args()
data_path=args.dataset
all_dataset=MyData(length,output_length,'train',input_dim,data_path,1)


def draw(dataset,n_clusters):
    
    load=[]#真实负载
    date=[]#日期信息
    number=[0 for i in range(n_clusters)]#每种类别的个数

    with torch.no_grad():
        for i in range(63,len(dataset),96):
            if i in [17727,47679,47775,47871,47967,48063,48159,48255,48351,48447,66303]:
                continue
            data,ans=dataset[i]
            ans=(ans-ans.mean())/ans.std()
            data=data.unsqueeze(0)
            ans=ans.unsqueeze(0).reshape(96)
            load.append(ans.tolist())

    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(load)
    centers=kmeans.cluster_centers_
    torch.save(torch.tensor(centers),'./checkpoint/init_weight')
    

draw(all_dataset,12)



