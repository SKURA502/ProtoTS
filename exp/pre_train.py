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
from model.Embedding_Learning import Embedding_Learning
from dataloader.dataloader import MyData
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, required=True)
parser.add_argument('--epoch', type=int, required=True)
args = parser.parse_args()

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     torch.backends.cudnn.deterministic = True
     np.random.seed(seed)
     random.seed(seed)
setup_seed(0)



epoch=args.epoch
batch_size=32
output_length=96
input_length=96*4
length=output_length+input_length

input_dim=23
output_dim=1

lr=1e-3
de=0.5
de_step=5

device=''
if torch.cuda.is_available():
    os.environ['device'] = 'cuda'
else:
    os.environ['device'] = 'cpu'

num_layer=2
dropout=0.3
embeding_dim=128
model_name="./checkpoint/Embedding_Learning"
data_path=args.dataset



def test_loss(pre,ans):
    
    ls=(((pre-ans)**2)).sum()
    ls1=torch.abs(pre-ans).sum()
    return ls,ls1



def test_function(batch_size,model,test_dataset,test_loss):
    error=0
    error1=0
    test_dataloader=DataLoader(test_dataset,batch_size=batch_size,shuffle=False)
    with torch.no_grad():
        model.eval()
        
        for data,ans in test_dataloader:
            prediction,encoder=model(data.to(os.environ['device']))
            ls,ls1=test_loss(prediction,ans.to(os.environ['device']))
            error=error+ls.item()
            error1=error1+ls1.item()

        model.train()
    return error/(len(test_dataset)*prediction.size()[1]*prediction.size()[2]),error1/(len(test_dataset)*prediction.size()[1]*prediction.size()[2])



def train(epoch,batch_size,model,train_dataset,vali_dataset,test_dataset,loss,test_function,optimizer,de,test_loss,de_step,model_name):
    train_dataloader=DataLoader(train_dataset,batch_size=int(batch_size),shuffle=True,drop_last=True)

    min_vali_loss=10000
    min_vali_num=0
    for i in range(epoch):
        print("now_learning_rate:"+str(optimizer.param_groups[0]["lr"]))
        with tqdm(total=len(train_dataloader)) as _tqdm:
            for j in range(1):    
                for data,ans in train_dataloader:

                    prediction,encoder=model(data.to(os.environ['device']))
                    ls=loss(prediction,ans.to(os.environ['device']))
                    optimizer.zero_grad()    
                    ls.backward()
                    optimizer.step()    
                    _tqdm.set_postfix(loss='{:.3f}'.format(ls))
                    _tqdm.update(1)

        vali_loss=test_function(batch_size,model,vali_dataset,test_loss)[1]
        min_vali_num=min_vali_num+1

        if vali_loss<min_vali_loss:
            torch.save(model.state_dict(),model_name)
            min_vali_loss=vali_loss
            min_vali_num=0

        elif min_vali_num>=5:
            break
        
        print("Epoch:   "+str(i)+"  vali loss   :"+str(vali_loss))
        print("Test loss   :"+str(test_function(batch_size,model,test_dataset,test_loss)))
        
        if (i+1)%de_step==0:
            optimizer.param_groups[0]["lr"]=optimizer.param_groups[0]["lr"]*de

    model.load_state_dict(torch.load(model_name,map_location='cpu'))
    end_ans=test_function(batch_size,model,test_dataset,test_loss)
    print("   loss   :"+str(end_ans))
    
    with open('result.txt','a') as f:
        f.write(model_name+str(end_ans)+'\n')



model=Embedding_Learning(
    input_dim=input_dim,
    mid_dim=embeding_dim,
    ext_dim=input_dim-output_dim,
    output_dim=output_dim,
    input_length=input_length,
    output_length=output_length,
    num_blocks=num_layer,
    dropout=dropout,
    norm_type='B',
    use_rev_in=1).to(os.environ.get('device'))






train_dataset=MyData(length,output_length,'train',input_dim,data_path,1)
vali_dataset=MyData(length,output_length,'vali',input_dim,data_path,1)
test_dataset=MyData(length,output_length,'test',input_dim,data_path,1)



optimizer=torch.optim.Adam(model.parameters(),lr=lr)
train(epoch,batch_size,model,train_dataset,vali_dataset,test_dataset,nn.L1Loss(),test_function,optimizer,de,test_loss,de_step,model_name)


