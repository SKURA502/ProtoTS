import torch
import torch.nn as nn
import os 
import copy
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

class Prototype_Layer(nn.Module):
    def __init__(self,prototype_dim,input_length,output_dim,init_prototype_num):
        
        super(Prototype_Layer,self).__init__()


        self.prototype_dim=prototype_dim
        self.input_length=input_length
        self.output_dim=output_dim
        self.init_prototype_num=init_prototype_num

        self.max_layer=1
        self.layer_prototype_num=[self.init_prototype_num]
        self.father_node=[[-1 for i in range(self.init_prototype_num)]]
        self.son_node=[[-1 for i in range(self.init_prototype_num)]]
        
        self.all_prototype=self.init_prototype_num
        self.time_embedding=nn.Linear(self.input_length,1)
        self.feature_embedding=nn.Linear(1,self.prototype_dim)
        self.time_embedding.apply(self.init_weight)
        self.feature_embedding.apply(self.init_weight)

        self.layer_bias=nn.ModuleList()
        self.layer_bias.append(nn.Sequential(nn.Linear(self.prototype_dim,256,bias=False),
        nn.GELU(),
        nn.Linear(256,self.init_prototype_num,bias=False)))
        self.layer_bias[0].apply(self.init_weight)

        self.layer_one=nn.Linear(self.prototype_dim,1)
        self.prototype_embedding=nn.ParameterList()
        self.prototype_embedding.append(nn.Parameter(torch.zeros(self.init_prototype_num,self.prototype_dim)/(4*(self.prototype_dim**0.5))))
        self.prototype_value=nn.ParameterList()
        self.prototype_value.append(nn.Parameter(torch.randn(self.init_prototype_num,self.input_length,self.output_dim)))
        
        self.output_linear=nn.Sequential(
            nn.Linear(self.prototype_dim+self.init_prototype_num,256),
            nn.GELU(),
            nn.Linear(256,1))

        self.patch_embedding=nn.Sequential(nn.Linear(self.input_length,self.input_length*2),
        nn.GELU(),
        nn.Linear(self.input_length*2,self.prototype_dim))

        self.error=[[0 for i in range(init_prototype_num)]]

        self.activate=nn.GELU()

    def forward(self,inputs,get_score):
        batch,length,embedding_dim=inputs.shape
        assert length==self.input_length
        assert embedding_dim==self.prototype_dim
        self.new_value=[]
        all_value_bias=[]
        
        all_ans=[torch.zeros((batch,self.input_length,self.output_dim)).to(os.environ['device']) for i in range(self.max_layer)]
        value_leaf=[torch.zeros(batch,self.input_length,self.output_dim).to(os.environ['device']) for i in range(self.max_layer)]
        value_non_leaf=[torch.zeros(batch,self.input_length,self.output_dim).to(os.environ['device']) for i in range(self.max_layer)]
        temp=self.layer_one(inputs)
        inputs=self.feature_embedding(temp)
        #inputs=self.activate(inputs)
        patch_embedding=self.patch_embedding(temp.transpose(1,2))
        self.embedding_temp=patch_embedding
        #print(patch_embedding.shape)
        all_score=[]
        #patch_embedding--->batch,1,embedding_dim
        #prototype_embedding--->prototype_num,prototype_dim

        #score=(((patch_embedding.expand(-1,self.init_prototype_num,-1)-self.prototype_embedding[0].unsqueeze(0).expand(batch,-1,-1))**2).sum(dim=-1))**0.5
        #score=score.reshape(batch,1,-1)
        score=torch.einsum('...ij,...jk->...ik',patch_embedding,self.prototype_embedding[0].unsqueeze(0).expand(batch,-1,-1).transpose(-1,-2))
        #score--->batch,1,prototype_num
        score=torch.softmax(score,dim=-1)
        all_score.append(score)
        value_bias=torch.abs((self.layer_bias[0](patch_embedding)))#batch,1,prototype_num

        self.new_value.append(value_bias.squeeze(1))
        all_value_bias.append(value_bias.unsqueeze(1))
        value_bias=value_bias.reshape(batch,self.init_prototype_num,1,1).expand(-1,-1,self.input_length,self.output_dim)
        #value_bias=torch.ones_like(value_bias)
        prototype_value=value_bias*(self.prototype_value[0].unsqueeze(0).expand(batch,-1,-1,-1))
        ans=(score.reshape(batch,self.init_prototype_num,1,1).expand(-1,-1,self.input_length,self.output_dim))*prototype_value
        #ans--->batch,init_prototype_num,input_length,output_dim

        for i in range(self.init_prototype_num):
            if self.son_node[0][i]==-1:
                value_leaf[0]=value_leaf[0]+ans[:,i:i+1,:,:].squeeze(1)
            else:
                value_non_leaf[0]=value_non_leaf[0]+ans[:,i:i+1,:,:].squeeze(1)
        

        for i in range(1,self.max_layer):

            score=torch.einsum('...ij,...jk->...ik',patch_embedding,self.prototype_embedding[i].unsqueeze(0).expand(batch,-1,-1).transpose(1,2))
            #score=(((patch_embedding.expand(-1,len(self.son_node[1]),-1)-self.prototype_embedding[i].unsqueeze(0).expand(batch,-1,-1))**2).sum(dim=-1))**0.5
            score=score.reshape(batch,1,-1)
            score=score.reshape(batch,1,-1,self.add_prototype_num)
            score=torch.softmax(score,dim=-1)#batch,1,prototype_num
            score=score.reshape(batch,1,-1)
            value_bias=torch.abs((self.layer_bias[i](inputs)).mean(dim=-2)).reshape(batch,self.layer_prototype_num[i])
            self.new_value.append(value_bias)
            #value_bias=torch.ones_like(value_bias)
            score_copy=copy.deepcopy(score.detach())
            for j in range(len(self.father_node[i])):
                bias_temp=value_bias[:,j:j+1].reshape(batch,1,1).expand(-1,self.input_length,self.output_dim)
                now_father_node=self.father_node[i][j]
                father_score=all_score[i-1][:,0:1,now_father_node:now_father_node+1]#batch,1,1
                node_value=self.prototype_value[i][j:j+1,:,:]#1,input_length,output_dim
                node_value=node_value.expand(batch,-1,-1)*bias_temp
                score_temp=score[:,0:1,j:j+1]*father_score#batch,1,1
                score_copy[:,0:1,j:j+1]=score_temp
                if self.son_node[i][j]==-1:
                    value_leaf[i]=value_leaf[i]+score_temp.expand(-1,self.input_length,self.output_dim)*node_value
                else:
                    value_non_leaf[i]=value_non_leaf[i]+score_temp.expand(-1,self.input_length,self.output_dim)*node_value
            all_score.append(score_copy.reshape(batch,1,-1))

        
        for i in range(self.max_layer):
            all_ans[i]=all_ans[i]+value_non_leaf[i]
            for j in range(i+1):
                all_ans[i]=all_ans[i]+value_leaf[j]

        all_ans.append(temp)
        if get_score==0:
            return all_ans
        else:
            return all_ans,all_score

    def init_error(self):
        self.error=[[0 for i in range(len(self.son_node[j]))] for j in range(len(self.son_node))]
        self.number_error=[[0 for i in range(len(self.son_node[j]))]for j in range(len(self.son_node))]
        self.all_prediction=[[[] for j in range(len(self.son_node[i]))]for i in range(self.max_layer)]
        self.all_error=[]
        self.all_score=[]
        self.all_ans=[]

    def judge_ans(self,prediction,ans,score,topk):
        batch,length,output_dim=ans.shape
        #print(len(score))
        assert batch==1
        for i in range(len(score)):
            score[i]=score[i].reshape(-1)
        self.all_score.append(score)
        #print(score[0].shape)

        ans_temp=(ans-ans.mean())/ans.std()
        self.all_ans.append(ans_temp.reshape(96).tolist())
        

        error_temp=[]
        for i in range(len(prediction)):
            error_temp.append((torch.abs(prediction[i]-ans)).mean().item())
        self.all_error.append(error_temp)#数据,layer
        

        # for i in range(len(prediction)):
        #     error_temp=(prediction[i]-ans).mean()
        #     score_temp=score[i]
        #     top_id=torch.topk(score_temp,topk,dim=-1,largest=True)[1].reshape(topk)
        #     for j in top_id:
        #         self.error[i][j]=self.error[i][j]+error_temp.item()
        #         self.number_error[i][j]=self.number_error[i][j]+1

        # for i in range(len(self.error)):
        #     for j in range(len(self.error[i])):
        #         try:
        #             self.error[i][j]=self.error[i][j]/self.number_error[i][j]
        #         except:
        #             self.error[i][j]=0

    def get_error(self,topk):
        #pass

        for i in range(self.max_layer):
            for j in range(len(self.son_node[i])):
                all_score=[]
                for k in range(len(self.all_score)):
                    all_score.append(self.all_score[k][i][j].item())

                sortid=sorted(range(len(all_score)),key=lambda k: all_score[k],reverse=True)
                for k in range(int(topk*len(sortid))):

                    self.error[i][j]=self.error[i][j]+self.all_error[sortid[k]][i]
                    self.number_error[i][j]=self.number_error[i][j]+1
                    self.all_prediction[i][j].append(self.all_ans[sortid[k]])


        for i in range(len(self.error)):
            for j in range(len(self.error[i])):
                try:
                    self.error[i][j]=self.error[i][j]/self.number_error[i][j]
                except:
                    self.error[i][j]=0
        
           



    def add_prototype(self,add_prototype_num,old_prototype,max_layer,max_prototype):
        self.add_prototype_num=add_prototype_num
        for i in range(self.max_layer):
            sort_id=sorted(range(len(self.error[i])),key=lambda k:self.error[i][k])
            sort_id=sort_id[:old_prototype]
            for j in range(len(sort_id)):
                try:
                    if self.son_node[i][sort_id[j]]!=-1:#已经有儿子了
                        continue


                    elif self.son_node[i][sort_id[j]]==-1 and self.all_prototype<max_prototype:#如果没有儿子
                        self.all_prototype=self.all_prototype+add_prototype_num

                        #load=self.all_prediction[i][sort_id[j]]

                        #kmeans = KMeans(n_clusters=add_prototype_num, random_state=0).fit(load)

                        #value_temp=kmeans.cluster_centers_
                        #value_temp=nn.Parameter(torch.tensor(value_temp).reshape(add_prototype_num,96,1)).to(os.environ['device'])

                        value_temp=self.prototype_value[i][sort_id[j]:sort_id[j]+1,:,:].repeat(add_prototype_num,1,1)
                        #noise=torch.randn(add_prototype_num,self.input_length,self.output_dim)/10
                        value_temp=nn.Parameter(value_temp).to(os.environ['device'])
                        if i<self.max_layer-1:#如果不是最后一层
                            prototype_embedding_temp=nn.Parameter(torch.zeros(add_prototype_num,self.prototype_dim)/(4*(self.prototype_dim**0.5))).to(os.environ['device'])
                            prototype_embedding_temp=torch.concat([self.prototype_embedding[i+1],prototype_embedding_temp],dim=-2)
                            self.prototype_embedding[i+1]=nn.Parameter(prototype_embedding_temp).to(os.environ['device'])

                            self.layer_prototype_num[i+1]=self.layer_prototype_num[i+1]+add_prototype_num


                            #value_temp=self.prototype_value[i][sort_id[j]:sort_id[j]+1,:,:].repeat(add_prototype_num,1,1)
                            #noise=torch.randn(add_prototype_num,self.input_length,self.output_dim)/10
                            #value_temp=nn.Parameter(value_temp).to(os.environ['device'])
                            value_temp=torch.concat([self.prototype_value[i+1],value_temp],dim=0)
                            self.prototype_value[i+1]=nn.Parameter(value_temp).to(os.environ['device'])


                            self.layer_bias[i+1]=nn.Sequential(nn.Linear(self.prototype_dim,256,bias=False),
                            nn.GELU(),
                            nn.Linear(256,self.layer_prototype_num[i+1],bias=False)
                            ).to(os.environ['device'])

                            self.layer_bias[i+1].apply(self.init_weight)

                            self.father_node[i+1]=self.father_node[i+1]+[sort_id[j] for w in range(add_prototype_num)]
                            self.son_node[i+1]=self.son_node[i+1]+[-1 for w in range(add_prototype_num)]
                            self.son_node[i][sort_id[j]]=1

                        elif i==self.max_layer-1 and self.max_layer<max_layer:#如果是最后一层
                            prototype_embedding_temp=nn.Parameter(torch.zeros(add_prototype_num,self.prototype_dim)/(4*(self.prototype_dim**0.5))).to(os.environ['device'])
                            
                            self.prototype_embedding.append(nn.Parameter(prototype_embedding_temp).to(os.environ['device']))
                            
                            self.layer_prototype_num.append(add_prototype_num)

                            #value_temp=self.prototype_value[i][sort_id[j]:sort_id[j]+1,:,:].repeat(add_prototype_num,1,1)
                            #noise=torch.randn(add_prototype_num,self.input_length,self.output_dim)/10
                            value_temp=nn.Parameter(value_temp).to(os.environ['device'])
                            self.prototype_value.append(value_temp)
                            
                            self.layer_bias.append(nn.Sequential(nn.Linear(self.prototype_dim,256,bias=False),
                            nn.GELU(),
                            nn.Linear(256,self.layer_prototype_num[i+1],bias=False)).to(os.environ['device']))
                            self.layer_bias[i+1].apply(self.init_weight)

                            self.max_layer=self.max_layer+1
                            self.father_node.append([sort_id[j] for w in range(add_prototype_num)])
                            self.son_node.append([-1 for w in range(add_prototype_num)])
                            self.son_node[i][sort_id[j]]=1

                except:
                    continue

    

    def init_weight(self,m):
        if isinstance(m,nn.Linear):
            input_dim=m.weight.shape[1]
            nn.init.normal_(m.weight,mean=0,std=1/((input_dim**0.5)))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
                
                
            
        

        

        
    

        

        


        
        


        