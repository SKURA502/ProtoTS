import os
import copy
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from sklearn.cluster import KMeans

class Prototype_Layer(nn.Module):
    def __init__(self, prototype_dim, input_length, output_dim, init_prototype_num, prototype_split_num):
        super(Prototype_Layer, self).__init__()

        self.prototype_dim = prototype_dim
        self.prototype_split_num = prototype_split_num
        self.input_length = input_length
        self.output_dim = output_dim
        self.prototype_num = [init_prototype_num]
        self.layer_num = 1

        self.layer_bias = nn.ModuleList()
        self.layer_bias.append(
            nn.Sequential(
                nn.Linear(self.prototype_dim, self.prototype_dim * 2, bias=False),
                nn.GELU(),
                nn.Linear(self.prototype_dim * 2, init_prototype_num, bias=False)
            )
        )

        self.prototype_embedding = nn.ParameterList()
        self.prototype_embedding.append(
            nn.Parameter(
                torch.zeros(init_prototype_num, self.prototype_dim)
            )
        )

        self.prototype_value = nn.ParameterList()
        self.prototype_value.append(
            nn.Parameter(
                torch.randn(init_prototype_num, self.input_length, self.output_dim)
            )
        )

        self.patch_embedding = nn.Sequential(
            nn.Linear(self.input_length, self.input_length * 2),
            nn.GELU(),
            nn.Linear(self.input_length * 2, self.prototype_dim)
        )

        self.error = [[0 for _ in range(init_prototype_num)]]
        self.activate = nn.GELU()

    def forward(self, x):
        batch, length, embedding_dim = x.shape
        
        patch_embedding = self.patch_embedding(x.mean(dim=-1, keepdim=True).transpose(1,2))

        all_score = []
        for i in range(0, self.layer_num):
            score = torch.einsum('...ij,...jk->...ik', patch_embedding, self.prototype_embedding[i].unsqueeze(0).expand(batch,-1,-1).transpose(1,2))

            if i != 0:
                score = score.reshape(batch, 1, -1, self.prototype_split_num)
                score = score.softmax(dim=-1)
                score = all_score[-1].unsqueeze(-1) * score
                score = score.reshape(batch, 1, -1)
            else:
                score = score.softmax(dim=-1)
            
            all_score.append(score)

        all_ans = []
        for i in range(0, self.layer_num):
            value_bias = torch.abs((self.layer_bias[i](patch_embedding)))
            value_bias = value_bias.reshape(batch, self.prototype_num[i], 1, 1).expand(-1, -1, self.input_length, self.output_dim)
            prototype_value = value_bias * (self.prototype_value[i].unsqueeze(0).expand(batch,-1,-1,-1))
            ans = all_score[i].reshape(batch, self.prototype_num[i], 1, 1).expand(-1, -1, self.input_length, self.output_dim) * prototype_value
            all_ans.append(ans.sum(dim=1))

        return all_ans, all_score

    def add_prototype(self, device):
        self.layer_num += 1

        current_prototype_num = self.prototype_num[-1] * self.prototype_split_num
        self.prototype_num.append(current_prototype_num)
        
        last_embedding = self.prototype_embedding[-1].detach()
        new_embedding  = last_embedding.repeat_interleave(self.prototype_split_num, dim=0)
        self.prototype_embedding.append(nn.Parameter(new_embedding).to(device))

        last_value = self.prototype_value[-1].detach()
        new_value  = last_value.repeat_interleave(self.prototype_split_num, dim=0)
        self.prototype_value.append(nn.Parameter(new_value).to(device))

        self.layer_bias.append(
            nn.Sequential(
                nn.Linear(self.prototype_dim, self.prototype_dim * 2, bias=False),
                nn.GELU(),
                nn.Linear(self.prototype_dim * 2, current_prototype_num, bias=False)
            ).to(device)
        )



        

        


            

        # for i in range(1,self.max_layer):

        #     score=torch.einsum('...ij,...jk->...ik',patch_embedding,self.prototype_embedding[i].unsqueeze(0).expand(batch,-1,-1).transpose(1,2))

        #     score=score.reshape(batch,1,-1)
        #     score=score.reshape(batch,1,-1,self.add_prototype_num)
        #     score=torch.softmax(score,dim=-1)#batch,1,prototype_num
        #     score=score.reshape(batch,1,-1)
        #     value_bias=torch.abs((self.layer_bias[i](inputs)).mean(dim=-2)).reshape(batch,self.layer_prototype_num[i])
        #     self.new_value.append(value_bias)

        #     score_copy=copy.deepcopy(score.detach())
        #     for j in range(len(self.father_node[i])):
        #         bias_temp=value_bias[:,j:j+1].reshape(batch,1,1).expand(-1,self.input_length,self.output_dim)
        #         now_father_node=self.father_node[i][j]
        #         father_score=all_score[i-1][:,0:1,now_father_node:now_father_node+1]#batch,1,1
        #         node_value=self.prototype_value[i][j:j+1,:,:]#1,input_length,output_dim
        #         node_value=node_value.expand(batch,-1,-1)*bias_temp
        #         score_temp=score[:,0:1,j:j+1]*father_score#batch,1,1
        #         score_copy[:,0:1,j:j+1]=score_temp
        #         if self.son_node[i][j]==-1:
        #             value_leaf[i]=value_leaf[i]+score_temp.expand(-1,self.input_length,self.output_dim)*node_value
        #         else:
        #             value_non_leaf[i]=value_non_leaf[i]+score_temp.expand(-1,self.input_length,self.output_dim)*node_value
        #     all_score.append(score_copy.reshape(batch,1,-1))

        
        # for i in range(self.max_layer):
        #     all_ans[i]=all_ans[i]+value_non_leaf[i]
        #     for j in range(i+1):
        #         all_ans[i]=all_ans[i]+value_leaf[j]

        # all_ans.append(temp)

        # return all_ans,all_score

    # def init_error(self):
    #     self.error=[[0 for i in range(len(self.son_node[j]))] for j in range(len(self.son_node))]
    #     self.number_error=[[0 for i in range(len(self.son_node[j]))]for j in range(len(self.son_node))]
    #     self.all_prediction=[[[] for j in range(len(self.son_node[i]))]for i in range(self.max_layer)]
    #     self.all_error=[]
    #     self.all_score=[]
    #     self.all_ans=[]

    # def judge_ans(self,prediction,ans,score,topk):
    #     batch,length,output_dim=ans.shape
        
    #     assert batch==1
    #     for i in range(len(score)):
    #         score[i]=score[i].reshape(-1)
    #     self.all_score.append(score)

    #     ans_temp=(ans-ans.mean())/ans.std()
    #     self.all_ans.append(ans_temp.reshape(96).tolist())
        

    #     error_temp=[]
    #     for i in range(len(prediction)):
    #         error_temp.append((torch.abs(prediction[i]-ans)).mean().item())
    #     self.all_error.append(error_temp)#数据,layer
        

    # def get_error(self,topk):

    #     for i in range(self.max_layer):
    #         for j in range(len(self.son_node[i])):
    #             all_score=[]
    #             for k in range(len(self.all_score)):
    #                 all_score.append(self.all_score[k][i][j].item())

    #             sortid=sorted(range(len(all_score)),key=lambda k: all_score[k],reverse=True)
    #             for k in range(int(topk*len(sortid))):

    #                 self.error[i][j]=self.error[i][j]+self.all_error[sortid[k]][i]
    #                 self.number_error[i][j]=self.number_error[i][j]+1
    #                 self.all_prediction[i][j].append(self.all_ans[sortid[k]])


    #     for i in range(len(self.error)):
    #         for j in range(len(self.error[i])):
    #             try:
    #                 self.error[i][j]=self.error[i][j]/self.number_error[i][j]
    #             except:
    #                 self.error[i][j]=0
        
           



    # def add_prototype(self,add_prototype_num,old_prototype,max_layer,max_prototype):
    #     self.add_prototype_num=add_prototype_num
    #     for i in range(self.max_layer):
    #         sort_id=sorted(range(len(self.error[i])),key=lambda k:self.error[i][k])
    #         sort_id=sort_id[:old_prototype]
    #         for j in range(len(sort_id)):
    #             try:
    #                 if self.son_node[i][sort_id[j]]!=-1:#已经有儿子了
    #                     continue


    #                 elif self.son_node[i][sort_id[j]]==-1 and self.all_prototype<max_prototype:#如果没有儿子
    #                     self.all_prototype=self.all_prototype+add_prototype_num

    #                     value_temp=self.prototype_value[i][sort_id[j]:sort_id[j]+1,:,:].repeat(add_prototype_num,1,1)
    #                     value_temp=nn.Parameter(value_temp).to(os.environ['device'])
    #                     if i<self.max_layer-1:#如果不是最后一层
    #                         prototype_embedding_temp=nn.Parameter(torch.zeros(add_prototype_num,self.prototype_dim)/(4*(self.prototype_dim**0.5))).to(os.environ['device'])
    #                         prototype_embedding_temp=torch.concat([self.prototype_embedding[i+1],prototype_embedding_temp],dim=-2)
    #                         self.prototype_embedding[i+1]=nn.Parameter(prototype_embedding_temp).to(os.environ['device'])

    #                         self.layer_prototype_num[i+1]=self.layer_prototype_num[i+1]+add_prototype_num

    #                         value_temp=torch.concat([self.prototype_value[i+1],value_temp],dim=0)
    #                         self.prototype_value[i+1]=nn.Parameter(value_temp).to(os.environ['device'])


    #                         self.layer_bias[i+1]=nn.Sequential(nn.Linear(self.prototype_dim,256,bias=False),
    #                         nn.GELU(),
    #                         nn.Linear(256,self.layer_prototype_num[i+1],bias=False)
    #                         ).to(os.environ['device'])

    #                         self.layer_bias[i+1].apply(self.init_weight)

    #                         self.father_node[i+1]=self.father_node[i+1]+[sort_id[j] for w in range(add_prototype_num)]
    #                         self.son_node[i+1]=self.son_node[i+1]+[-1 for w in range(add_prototype_num)]
    #                         self.son_node[i][sort_id[j]]=1

    #                     elif i==self.max_layer-1 and self.max_layer<max_layer:#如果是最后一层
    #                         prototype_embedding_temp=nn.Parameter(torch.zeros(add_prototype_num,self.prototype_dim)/(4*(self.prototype_dim**0.5))).to(os.environ['device'])
                            
    #                         self.prototype_embedding.append(nn.Parameter(prototype_embedding_temp).to(os.environ['device']))
                            
    #                         self.layer_prototype_num.append(add_prototype_num)

    #                         value_temp=nn.Parameter(value_temp).to(os.environ['device'])
    #                         self.prototype_value.append(value_temp)
                            
    #                         self.layer_bias.append(nn.Sequential(nn.Linear(self.prototype_dim,256,bias=False),
    #                         nn.GELU(),
    #                         nn.Linear(256,self.layer_prototype_num[i+1],bias=False)).to(os.environ['device']))
    #                         self.layer_bias[i+1].apply(self.init_weight)

    #                         self.max_layer=self.max_layer+1
    #                         self.father_node.append([sort_id[j] for w in range(add_prototype_num)])
    #                         self.son_node.append([-1 for w in range(add_prototype_num)])
    #                         self.son_node[i][sort_id[j]]=1

    #             except:
    #                 continue

    

    def init_weight(self,m):
        if isinstance(m,nn.Linear):
            input_dim=m.weight.shape[1]
            nn.init.normal_(m.weight,mean=0,std=1/((input_dim**0.5)))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
                
                
            
        

        

        
    

        

        


        
        


        