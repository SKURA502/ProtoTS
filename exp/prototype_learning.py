import os
import argparse
import random
import pickle
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.embedding import Embedding_Learning
from model.prototype import Prototype
from dataloader.dataloader import LOF_Dataset



def get_args():
    parser = argparse.ArgumentParser(description="Prototype-enhanced Training (formatted like the reference)")

    parser.add_argument('--dataset', type=str, required=True, help='Path to dataset CSV / root')
    parser.add_argument('--epoch', type=int, required=True, help='Number of training epochs')

    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--output_length', type=int, default=96, help='Output sequence length')
    parser.add_argument('--input_length', type=int, default=96 * 4, help='Input sequence length')
    parser.add_argument('--input_dim', type=int, default=23, help='Input feature dimension')
    parser.add_argument('--output_dim', type=int, default=1, help='Output dimension')

    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--de', type=float, default=0.5, help='Learning rate decay factor')
    parser.add_argument('--de_step', type=int, default=2, help='Learning rate decay step (epochs)')

    parser.add_argument('--num_layer', type=int, default=2, help='Number of blocks/layers')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--embed_dim', type=int, default=128, help='Embedding dimension')
    parser.add_argument('--bottle_dim_p', type=int, default=0.1, help='percentage of Embedding dimension')

    parser.add_argument('--prototype_num', type=int, default=12, help='Number of root prototypes')
    parser.add_argument('--prototype_layer_num', type=int, default=2, help='Number of prototype layers')
    parser.add_argument('--prototype_split_num', type=int, default=2, help='Number of each prototype can split into')

    parser.add_argument('--pretrain_checkpoint', type=str, default='None', help='pretrained embedding checkpoints')
    parser.add_argument('--init_weight', type=str, default='None', help='Path to init_weight tensor')

    return parser.parse_args()


def set_seed(seed: int = 0) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    np.random.seed(seed)
    random.seed(seed)

def train_loss(pred, ans, score):

    batch_size = ans.size(0)
    prototype_num = score.size(2)

    ls = 0
    for i in range(len(pred) - 1):
        ls += 0.1 * nn.L1Loss()(pred[i], ans)

    ls += nn.L1Loss()(pred[-1], ans)
    
    entropy = -torch.sum(score * torch.log(score + 1e-8), dim=-1)
    ls += (1e-3) * torch.mean(entropy)

    return ls


def test_loss(pred, ans):
    mse = ((pred - ans) ** 2).sum()
    mae = torch.abs(pred - ans).sum()
    return mse, mae


@torch.no_grad()
def evaluate_with_prototype(model, prototype_model, dataset, batch_size, device):
    model.eval()
    prototype_model.eval()

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_mse, total_mae = 0.0, 0.0
    denom = None

    for data, ans in dataloader:
        data = data.to(device)
        ans = ans.to(device)

        pred_raw, encoder = model(data)
        pred_list, _ = prototype_model(encoder, data)
        pred = model.embeding.denorm(pred_list[-1])

        mse, mae = test_loss(pred, ans)
        total_mse += mse.item()
        total_mae += mae.item()

        if denom is None:
            denom = len(dataset) * pred.size(1) * pred.size(2)

    model.train()
    prototype_model.train()
    return total_mse / denom, total_mae / denom


def train_loop(
    model,
    prototype_model,
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size,
    num_epochs,
    prototype_layer_num,
    optimizer,
    lr,
    lr_decay_factor,
    lr_decay_step,
    checkpoint_path_model,
    checkpoint_path_prototype,
    init_weight_path,
    device
):
    if os.path.exists(init_weight_path):
        init_value = torch.load(init_weight_path, map_location=device).float().to(device)
        with torch.no_grad():
            prototype_model.prototype.prototype_value[0].data = init_value.reshape(
                prototype_model.prototype.prototype_value[0].shape
            )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    best_val_mae = float('inf')
    patience_counter = 0
    time_step = 0

    current_layer_num = 1
    current_lr = optimizer.param_groups[0]["lr"]

    for epoch in range(num_epochs):
        print(f"[Epoch {epoch + 1}/{num_epochs}] Current LR = {optimizer.param_groups[0]['lr']:.6f}")

        # with tqdm(total=len(train_loader), desc="Training") as pbar:
        for data, ans in train_loader:
            data = data.to(device)
            ans = ans.to(device)

            _, embd = model(data)
            pred_list, score = prototype_model(embd, data)
            for i in range(current_layer_num):
                pred_list[i] = model.embeding.denorm(pred_list[i])

            loss = train_loss(
                pred_list,
                ans.to(device),
                score[0]
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

                # pbar.set_postfix(loss=f"{loss.item():.4f}")
                # pbar.update(1)

        _, val_mae = evaluate_with_prototype(model, prototype_model, val_dataset, batch_size, device)
        print(f"Validation MAE: {val_mae:.6f}")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path_model)
            torch.save(prototype_model.state_dict(), checkpoint_path_prototype)
            print(f"Base model saved at {checkpoint_path_model}")
            print(f"Prototype state saved at {checkpoint_path_prototype}")
        else:
            patience_counter += 1
            if patience_counter >= 5 and current_layer_num < prototype_layer_num:
                model.load_state_dict(torch.load(checkpoint_path_model, map_location=device))
                prototype_model.load_state_dict(torch.load(checkpoint_path_prototype, map_location=device))
                step_mse, step_mae = evaluate_with_prototype(model, prototype_model, test_dataset, batch_size, device)
                print(f"{current_layer_num} Layers Test Results -> MSE: {step_mse:.6f}, MAE: {step_mae:.6f}")
                
                
                current_lr = 5e-4
                optimizer = torch.optim.Adam(
                    [{"params": prototype_model.parameters()}], # , {"params": model.parameters()}
                    lr=current_lr
                )

                current_layer_num += 1
                prototype_model.prototype.add_prototype(device)

                best_val_mae = float('inf')
                patience_counter = 0
                time_step = 0

        time_step += 1

        if time_step % lr_decay_step == 0:
            current_lr *= lr_decay_factor

        optimizer.param_groups[0]["lr"] = current_lr

        # test_mse, test_mae = evaluate_with_prototype(model, prototype_model, test_dataset, batch_size, device)
        # print(f"Test -> MSE: {test_mse:.6f}, MAE: {test_mae:.6f}")

    # model.load_state_dict(torch.load(checkpoint_path_model, map_location=device))
    # prototype_model.load_state_dict(torch.load(checkpoint_path_prototype, map_location=device))
    final_mse, final_mae = evaluate_with_prototype(model, prototype_model, test_dataset, batch_size, device)
    print(f"Final Test Results -> MSE: {final_mse:.6f}, MAE: {final_mae:.6f}")

    with open('result.txt', 'a') as f:
        f.write(f"{checkpoint_path_model} | {checkpoint_path_prototype} -> (MSE: {final_mse:.6f}, MAE: {final_mae:.6f})\n")

def main():
    args = get_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.environ['device'] = device
    print(f"Using device: {device}")

    set_seed(0)

    model_filename = (
        f"{os.path.splitext(os.path.basename(args.dataset))[0]}_"
        f"OL{args.output_length}_"
        f"IL{args.input_length}_"
        f"L{args.num_layer}_"
        f"D{args.dropout}_"
        f"EMB{args.embed_dim}.pth"
    )
    model_path = os.path.join("./checkpoint/prototype_learning", model_filename)
    
    prototype_filename = (
        f"{os.path.splitext(os.path.basename(args.dataset))[0]}_"
        f"OL{args.output_length}_"
        f"IL{args.input_length}_"
        f"PN{args.prototype_num}.pth"
    )
    prototype_path = os.path.join("./checkpoint/prototype_learning", prototype_filename)

    model = Embedding_Learning(
        input_dim=args.input_dim,
        mid_dim=args.embed_dim,
        ext_dim=args.input_dim - args.output_dim,
        output_dim=args.output_dim,
        bottle_dim_p=args.bottle_dim_p,
        input_length=args.input_length,
        output_length=args.output_length,
        num_blocks=args.num_layer,
        dropout=args.dropout,
        norm_type='B',
        use_rev_in=1
    ).to(device)
    
    model = Embedding_Learning(
        input_dim=args.input_dim,
        mid_dim=args.embed_dim,
        ext_dim=args.input_dim - args.output_dim,
        output_dim=args.output_dim,
        bottle_dim_p=args.bottle_dim_p,
        input_length=args.input_length,
        output_length=args.output_length,
        num_blocks=args.num_layer,
        dropout=args.dropout,
        norm_type='B',
        use_rev_in=1
    ).to(device)

    prototype_model = Prototype(
        prototype_num=args.prototype_num,
        prototype_dim=args.embed_dim,
        output_dim=args.output_dim,
        input_length=args.output_length,
        prototype_split_num=args.prototype_split_num
    ).to(device)

    if os.path.exists(args.pretrain_checkpoint):
        model.load_state_dict(torch.load(args.pretrain_checkpoint, map_location=device))
        print("Successfully load pretrain checkpoint!")

    train_data = LOF_Dataset(args.input_length, args.output_length, 'train', args.input_dim, args.dataset)
    val_data   = LOF_Dataset(args.input_length, args.output_length, 'vali',  args.input_dim, args.dataset)
    test_data  = LOF_Dataset(args.input_length, args.output_length, 'test',  args.input_dim, args.dataset)

    optimizer = torch.optim.Adam(
        [{"params": prototype_model.parameters()}, {"params": model.parameters()}], 
        lr=args.lr
    )

    train_loop(
        model=model,
        prototype_model=prototype_model,
        train_dataset=train_data,
        val_dataset=val_data,
        test_dataset=test_data,
        batch_size=args.batch_size,
        num_epochs=args.epoch,
        prototype_layer_num=args.prototype_layer_num,
        optimizer=optimizer,
        lr=args.lr,
        lr_decay_factor=args.de,
        lr_decay_step=args.de_step,
        checkpoint_path_model=model_path,
        checkpoint_path_prototype=prototype_path,
        init_weight_path=args.init_weight,
        device=device
    )


if __name__ == "__main__":
    main()

# parser = argparse.ArgumentParser()
# parser.add_argument('--dataset', type=str, required=True)
# parser.add_argument('--epoch', type=int, required=True)
# args = parser.parse_args()


# epoch=args.epoch
# batch_size=32
# output_length=96
# input_length=96*4
# length=output_length+input_length

# input_dim=23
# output_dim=1

# lr=1e-3
# de=0.5
# de_step=2

# device=''
# if torch.cuda.is_available():
#     os.environ['device'] = 'cuda'
# else:
#     os.environ['device'] = 'cpu'

# num_layer=2
# dropout=0.3
# embeding_dim=128

# prototype_num=12
# prototype_dim=embeding_dim

# model_name="./checkpoint/Embedding_Learning"
# data_path=args.dataset


# def setup_seed(seed):
#      torch.manual_seed(seed)
#      torch.cuda.manual_seed_all(seed)
#      torch.backends.cudnn.deterministic = True
#      np.random.seed(seed)
#      random.seed(seed)
# setup_seed(2026)


# def train_loss(pre,ans,score,shift):
#     batch_size = ans.size()[0]
#     prototype_num = score.size()[2]


#     num=len(pre)
#     ls=(torch.abs(pre[-1]-ans)).mean()
#     for i in range(num-1):
#         ls=ls+(torch.abs(pre[i]-ans)).mean()
    
#     score = score.reshape(batch_size, prototype_num)
#     shift = shift.reshape(batch_size, prototype_num)
#     value = score * shift
#     mean = value.mean(dim=-1, keepdim=True)
#     std  = value.mean(dim=-1, keepdim=True)
#     threshold = mean - 0.5 * std
#     check = value < threshold
#     ls += (5e-3) * (score[check].mean() + (1 - score[~check]).mean())

#     return ls



# def test_loss(pre,ans):
    
#     ls=(((pre-ans)**2)).sum()
#     ls1=torch.abs(pre-ans).sum()
#     return ls,ls1



# def test_function(batch_size,model,test_dataset,test_loss,prototype_model):
#     error=0
#     error1=0
#     test_dataloader=DataLoader(test_dataset,batch_size=batch_size,shuffle=False)
#     with torch.no_grad():
#         model.eval()
#         prototype_model.eval()
#         for data,ans in test_dataloader:
#             prediction,encoder=model(data.to(os.environ['device']))
#             prediction=prototype_model(encoder,data)
#             for i in range(len(prediction)):
#                 prediction[i]=model.embeding.denorm(prediction[i])
#             prediction=prediction[-2]
#             ls,ls1=test_loss(prediction,ans.to(os.environ['device']))
#             error=error+ls.item()
#             error1=error1+ls1.item()

#         model.train()
#         prototype_model.train()
#     return error/(len(test_dataset)*prediction.size()[1]*prediction.size()[2]),error1/(len(test_dataset)*prediction.size()[1]*prediction.size()[2])



# def get_grad(model):
#     for name, parms in model.named_parameters():	
#         print('-->name:', name)
#         print('-->para:', parms)
#         print('-->grad_value:',parms.grad)
#         print("===")



# def train(epoch,batch_size,model,train_dataset,vali_dataset,test_dataset,loss,test_function,optimizer,de,test_loss,de_step,prototype_model):
#     train_dataloader=DataLoader(train_dataset,batch_size=int(batch_size),shuffle=True,drop_last=True)

#     min_vali_loss=10000
#     min_vali_num=0
#     temp=optimizer.param_groups[0]["lr"]
#     for i in range(epoch):
#         print("now_learning_rate:"+str(optimizer.param_groups[0]["lr"]))
#         with tqdm(total=len(train_dataloader)) as _tqdm:
#             for j in range(1):    
#                 for data,ans in train_dataloader:
#                     #with torch.no_grad():
#                     prediction,encoder=model(data.to(os.environ['device']))
#                     prediction,score=prototype_model(encoder=encoder,x=data,get_score=1)
#                     for k in range(len(prediction)):
#                         prediction[k]=model.embeding.denorm(prediction[k])
#                     ls=loss(prediction,ans.to(os.environ['device']),score[0],prototype_model.prototype.new_value[0])
#                     optimizer.zero_grad()    
#                     ls.backward()
#                     optimizer.step() 

 
#                     _tqdm.set_postfix(loss='{:.3f}'.format(ls/(len(prediction))))
#                     _tqdm.update(1)

#         vali_loss=test_function(batch_size,model,vali_dataset,test_loss,prototype_model)[1]
#         min_vali_num=min_vali_num+1

#         if vali_loss<min_vali_loss:
#             torch.save(model.state_dict(),model_name)
#             with open('./checkpoint/model.pkl', 'wb') as f:
#                 pickle.dump(prototype_model, f)
#             min_vali_loss=vali_loss
#             min_vali_num=0

#         elif min_vali_num>=5:
#             break

            
#         print("Epoch:   "+str(i)+"  vali loss   :"+str(vali_loss))
#         print("Test loss   :"+str(test_function(batch_size,model,test_dataset,test_loss,prototype_model)))
#         if (i+1)%de_step==0:
#             temp=temp*de
#         if (i+1)%5==0:
#             add_prototype_function(model,prototype_model,train_dataset)
#             optimizer=torch.optim.Adam(prototype_model.parameters(),lr=lr)
#             temp=5e-4
#         optimizer.param_groups[0]["lr"]=temp


#     end_ans=test_function(batch_size,model,test_dataset,test_loss,prototype_model)
#     print("   loss   :"+str(end_ans))
    



# model=Embedding_Learning(
#     input_dim=input_dim,
#     mid_dim=embeding_dim,
#     ext_dim=input_dim-output_dim,
#     output_dim=output_dim,
#     input_length=input_length,
#     output_length=output_length,
#     num_blocks=num_layer,
#     dropout=dropout,
#     norm_type='B',
#     use_rev_in=1).to(os.environ.get('device'))

# prototype_model=Prototype(
#     prototype_num=prototype_num,
#     prototype_dim=prototype_dim,
#     output_dim=output_dim,
#     input_length=output_length
# ).to(os.environ.get('device'))



# def add_prototype_function(model,prototype_model,train_dataset):
#     with torch.no_grad():

#         model.eval()
#         prototype_model.eval()
#         prototype_model.prototype.init_error()
#         for i in range((len(train_dataset))//96-1):
#             y1=[]
#             y2=[]
#             data,ans=train_dataset[i*96+63]
#             data=data.unsqueeze(0)
#             ans=ans.unsqueeze(0)
#             prediction,encoder=model(data.to(os.environ.get('device')))
#             prediction,score=prototype_model(encoder,data,get_score=1)
#             prediction=prediction[:len(prediction)-1]
            
#             for j in range(len(prediction)):
#                 prediction[j]=model.embeding.denorm(prediction[j])
            
#             for i in range(len(score)):
#                 score[i]=score[i]*prototype_model.prototype.new_value[i]
            
#             prototype_model.prototype.judge_ans(prediction,ans.to(os.environ['device']),score,3)

#         prototype_model.prototype.get_error(0.1)
#         prototype_model.prototype.add_prototype(3,2,2,24)
        
#         fig,ax=plt.subplots(3,24)
#         for i in range(len(prototype_model.prototype.prototype_value)):
#             for j in range(len(prototype_model.prototype.prototype_value[i])):
#                 ax[i][j].plot(range(96),prototype_model.prototype.prototype_value[i][j].reshape(96).tolist())
#         plt.show()
#         model.train()
#         prototype_model.train()





# #model.load_state_dict(torch.load(model_name,map_location='cpu'))

# init_value=torch.load('./checkpoint/init_weight').float().to(os.environ.get('device'))

# with torch.no_grad():
#   prototype_model.prototype.prototype_value[0].data=init_value.reshape(prototype_num,96,1)


# train_dataset=MyData(length,output_length,'train',input_dim,data_path,1)
# vali_dataset=MyData(length,output_length,'vali',input_dim,data_path,1)
# test_dataset=MyData(length,output_length,'test',input_dim,data_path,1)
# optimizer=torch.optim.Adam([{"params":prototype_model.parameters()},{"params":model.parameters()}],lr=lr)
# train(epoch,batch_size,model,train_dataset,vali_dataset,test_dataset,train_loss,test_function,optimizer,de,test_loss,de_step,prototype_model)

