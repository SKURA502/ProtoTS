
import os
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
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from tqdm import tqdm,trange
import matplotlib
from datetime import datetime
import copy
import numpy as np
import random
from model.Embedding_Learning import Embedding_Learning
from dataloader.dataloader import MyData
from model.Prototype import Prototype
import argparse
import pickle

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, required=True)
parser.add_argument('--epoch', type=int, required=True)
args = parser.parse_args()


epoch=args.epoch
batch_size=32
output_length=96
input_length=96*4
length=output_length+input_length

input_dim=23
output_dim=1

lr=1e-3
de=0.5
de_step=2

device=''
if torch.cuda.is_available():
    os.environ['device'] = 'cuda'
else:
    os.environ['device'] = 'cpu'

num_layer=2
dropout=0.3
embeding_dim=128

prototype_num=12
prototype_dim=embeding_dim

model_name="./checkpoint/Embedding_Learning"
data_path=args.dataset


def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     torch.backends.cudnn.deterministic = True
     np.random.seed(seed)
     random.seed(seed)
setup_seed(2026)


def train_loss(pre,ans,score,shift):
    batch_size = ans.size()[0]
    prototype_num = score.size()[2]


    num=len(pre)
    ls=(torch.abs(pre[-1]-ans)).mean()
    for i in range(num-1):
        ls=ls+(torch.abs(pre[i]-ans)).mean()
    
    score = score.reshape(batch_size, prototype_num)
    shift = shift.reshape(batch_size, prototype_num)
    value = score * shift
    mean = value.mean(dim=-1, keepdim=True)
    std  = value.mean(dim=-1, keepdim=True)
    threshold = mean - 0.5 * std
    check = value < threshold
    ls += (5e-3) * (score[check].mean() + (1 - score[~check]).mean())

    return ls



def test_loss(pre,ans):
    
    ls=(((pre-ans)**2)).sum()
    ls1=torch.abs(pre-ans).sum()
    return ls,ls1



def test_function(batch_size,model,test_dataset,test_loss,prototype_model):
    error=0
    error1=0
    test_dataloader=DataLoader(test_dataset,batch_size=batch_size,shuffle=False)
    with torch.no_grad():
        model.eval()
        prototype_model.eval()
        for data,ans in test_dataloader:
            prediction,encoder=model(data.to(os.environ['device']))
            prediction=prototype_model(encoder,data)
            for i in range(len(prediction)):
                prediction[i]=model.embeding.denorm(prediction[i])
            prediction=prediction[-2]
            ls,ls1=test_loss(prediction,ans.to(os.environ['device']))
            error=error+ls.item()
            error1=error1+ls1.item()

        model.train()
        prototype_model.train()
    return error/(len(test_dataset)*prediction.size()[1]*prediction.size()[2]),error1/(len(test_dataset)*prediction.size()[1]*prediction.size()[2])



def get_grad(model):
    for name, parms in model.named_parameters():	
        print('-->name:', name)
        print('-->para:', parms)
        print('-->grad_value:',parms.grad)
        print("===")



def train(epoch,batch_size,model,train_dataset,vali_dataset,test_dataset,loss,test_function,optimizer,de,test_loss,de_step,prototype_model):
    train_dataloader=DataLoader(train_dataset,batch_size=int(batch_size),shuffle=True,drop_last=True)

    min_vali_loss=10000
    min_vali_num=0
    temp=optimizer.param_groups[0]["lr"]
    for i in range(epoch):
        print("now_learning_rate:"+str(optimizer.param_groups[0]["lr"]))
        with tqdm(total=len(train_dataloader)) as _tqdm:
            for j in range(1):    
                for data,ans in train_dataloader:
                    #with torch.no_grad():
                    prediction,encoder=model(data.to(os.environ['device']))
                    prediction,score=prototype_model(encoder=encoder,x=data,get_score=1)
                    for k in range(len(prediction)):
                        prediction[k]=model.embeding.denorm(prediction[k])
                    ls=loss(prediction,ans.to(os.environ['device']),score[0],prototype_model.prototype.new_value[0])
                    optimizer.zero_grad()    
                    ls.backward()
                    optimizer.step() 

 
                    _tqdm.set_postfix(loss='{:.3f}'.format(ls/(len(prediction))))
                    _tqdm.update(1)

        vali_loss=test_function(batch_size,model,vali_dataset,test_loss,prototype_model)[1]
        min_vali_num=min_vali_num+1

        if vali_loss<min_vali_loss:
            torch.save(model.state_dict(),model_name)
            with open('./checkpoint/model.pkl', 'wb') as f:
                pickle.dump(prototype_model, f)
            min_vali_loss=vali_loss
            min_vali_num=0

        elif min_vali_num>=5:
            break

            
        print("Epoch:   "+str(i)+"  vali loss   :"+str(vali_loss))
        print("Test loss   :"+str(test_function(batch_size,model,test_dataset,test_loss,prototype_model)))
        if (i+1)%de_step==0:
            temp=temp*de
        if (i+1)%5==0:
            add_prototype_function(model,prototype_model,train_dataset)
            optimizer=torch.optim.Adam(prototype_model.parameters(),lr=lr)
            temp=5e-4
        optimizer.param_groups[0]["lr"]=temp


    end_ans=test_function(batch_size,model,test_dataset,test_loss,prototype_model)
    print("   loss   :"+str(end_ans))
    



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

prototype_model=Prototype(
    prototype_num=prototype_num,
    prototype_dim=prototype_dim,
    output_dim=output_dim,
    input_length=output_length
).to(os.environ.get('device'))



def add_prototype_function(model,prototype_model,train_dataset):
    with torch.no_grad():

        model.eval()
        prototype_model.eval()
        prototype_model.prototype.init_error()
        for i in range((len(train_dataset))//96-1):
            y1=[]
            y2=[]
            data,ans=train_dataset[i*96+63]
            data=data.unsqueeze(0)
            ans=ans.unsqueeze(0)
            prediction,encoder=model(data.to(os.environ.get('device')))
            prediction,score=prototype_model(encoder,data,get_score=1)
            prediction=prediction[:len(prediction)-1]
            
            for j in range(len(prediction)):
                prediction[j]=model.embeding.denorm(prediction[j])
            
            for i in range(len(score)):
                score[i]=score[i]*prototype_model.prototype.new_value[i]
            
            prototype_model.prototype.judge_ans(prediction,ans.to(os.environ['device']),score,3)

        prototype_model.prototype.get_error(0.1)
        prototype_model.prototype.add_prototype(3,2,2,24)
        
        fig,ax=plt.subplots(3,24)
        for i in range(len(prototype_model.prototype.prototype_value)):
            for j in range(len(prototype_model.prototype.prototype_value[i])):
                ax[i][j].plot(range(96),prototype_model.prototype.prototype_value[i][j].reshape(96).tolist())
        plt.show()
        model.train()
        prototype_model.train()





#model.load_state_dict(torch.load(model_name,map_location='cpu'))

init_value=torch.load('./checkpoint/init_weight').float().to(os.environ.get('device'))

with torch.no_grad():
  prototype_model.prototype.prototype_value[0].data=init_value.reshape(prototype_num,96,1)


train_dataset=MyData(length,output_length,'train',input_dim,data_path,1)
vali_dataset=MyData(length,output_length,'vali',input_dim,data_path,1)
test_dataset=MyData(length,output_length,'test',input_dim,data_path,1)
optimizer=torch.optim.Adam([{"params":prototype_model.parameters()},{"params":model.parameters()}],lr=lr)
train(epoch,batch_size,model,train_dataset,vali_dataset,test_dataset,train_loss,test_function,optimizer,de,test_loss,de_step,prototype_model)

