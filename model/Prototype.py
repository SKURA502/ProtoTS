import torch
import torch.nn as nn
from layer.prototype import Prototype_Layer
from layer.align_block import align

class Prototype(nn.Module):
    def __init__(self,prototype_num,prototype_dim,input_length,output_dim):
        super(Prototype,self).__init__()

        self.prototype_num=prototype_num
        self.prototype_dim=prototype_dim
        self.output_dim=output_dim
        self.input_length=input_length

        self.alpha = nn.Parameter(torch.tensor(0.0))

        self.prototype=Prototype_Layer(
            prototype_dim=self.prototype_dim,
            init_prototype_num=self.prototype_num,
            input_length=self.input_length,
            output_dim=self.output_dim)

        self.align_layer=align()
    def forward(self,encoder,x,get_score=0):
        encoder=self.align_layer(x,encoder,self.input_length)

        if get_score == 0:
            output = self.prototype(encoder, get_score=0)
        else:
            output, score = self.prototype(encoder, get_score=1)

        output = self.align_layer.backward(output,self.input_length)

        #for i in range(len(output)-1):
        #    output[i+1]=output[i]+output[i+1]

        if get_score == 0:
            return output
        else:
            return output, score