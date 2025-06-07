import pandas as pd
from torch.utils import data
import torch
import re
from torch.utils.data import DataLoader
import math
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm,trange
from datetime import datetime
import sxtwl
import copy
import json
import numpy as np
import os
import random


class MyData(data.Dataset):
    def __init__(self,length,output_length,train,in_dim,data_path,section):
        
        self.in_dim=in_dim
        self.output_length=output_length
        self.length=length
        self.data_path=data_path
        self.section=section

        mask=[1 for i in range(self.length)]
        for i in range(self.output_length):
            mask[self.length-1-i]=0
        self.mask=torch.Tensor(mask).reshape(self.length,1)

        self.get_data(train,data_path)
                
    def __getitem__(self,index):
        


        start_id=index
        mid_id=start_id+self.length-self.output_length
        end_id=start_id+self.length

        input_feature=torch.Tensor(self.input[start_id:end_id])
        input_ans=torch.Tensor(self.output[start_id:end_id])*self.mask

        input_data=torch.concat([input_feature,input_ans],dim=-1)
        ans=torch.Tensor(self.output[mid_id:end_id])#预测值答案
        #print(input_data.shape)
        return (input_data.reshape(self.length,self.in_dim).detach(),
        ans.reshape(self.output_length,1).detach())
        
    
    def get_data(self,train,data_path):

        self.input=[]
        self.output=[]
        self.mean=[]
        self.train=train
        dataset = pd.read_csv(data_path,encoding="utf-8")
        # dataset.drop('Unnamed: 0', axis=1, inplace=True)
        self.output=dataset['load'].values.reshape(-1,1).tolist()
        dataset.drop('load', axis=1, inplace=True)
        self.input=dataset.values.tolist()

        if train=='train' or train=='test' or train=='vali':
            train_end=int(0.7*len(self.input))
            val_end=int(0.8*len(self.input))
        else:
            train_end=len(self.input)


        self.ans_type = StandardScaler()
        self.ans_data = self.ans_type.fit_transform(self.output[int((1-self.section)*train_end):train_end])

        if train=='train':
            self.input=self.input[int((1-self.section)*train_end):train_end]
            self.output=self.output[int((1-self.section)*train_end):train_end]
        elif train=='vali':
            self.input=self.input[train_end:val_end]
            self.output=self.output[train_end:val_end]
        elif train=='test':
            self.input=self.input[val_end:]
            self.output=self.output[val_end:]
        
        else:
            pass
        
        self.output = self.ans_type.transform(self.output)    


    def inver_data(self,inputs):
        outputs=inputs*self.ans_type.scale_[0]+self.ans_type.mean_[0]
        return outputs


    def __len__(self):
        return len(self.input)-self.length+1

    

    



                    
                    
