import torch
from torch import nn
from torch.nn import functional as F

class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight):ctx.weight=weight;return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return -ctx.weight*g,None
class DomainModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.LayerNorm(960),nn.Linear(960,128),nn.ReLU())
        self.quality=nn.Linear(128,3)
        self.domain=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,2))
    def forward(self,x,mode,weight):
        z=self.encoder(x)
        d=Reverse.apply(z,weight) if mode=='dann' else z
        return self.quality(z),self.domain(d)
class Mixer(nn.Module):
    def __init__(self,grid,kind):
        super().__init__();self.grid=grid;self.kind=kind
        self.proj=nn.Linear(960,128)
        self.pos=nn.Parameter(torch.zeros(1,grid*grid,128))
        nn.init.normal_(self.pos,std=.02)
        self.norm=nn.LayerNorm(128)
        if kind=='attention':self.mix=nn.MultiheadAttention(128,4,batch_first=True)
        else:
            hidden=round((4*128*128+4*128-grid*grid)/(2*grid*grid+1))
            self.mix=nn.Sequential(nn.Linear(grid*grid,hidden),nn.GELU(),nn.Linear(hidden,grid*grid))
        self.ff=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.GELU(),nn.Linear(256,128))
        self.head=nn.Linear(128,3)
    def forward(self,x):
        x=F.adaptive_avg_pool2d(x.float(),(self.grid,self.grid)).flatten(2).transpose(1,2)
        x=self.proj(x)+self.pos
        z=self.norm(x)
        if self.kind=='attention':z=self.mix(z,z,z,need_weights=False)[0]
        else:z=self.mix(z.transpose(1,2)).transpose(1,2)
        x=x+z;x=x+self.ff(x)
        return self.head(x.mean(1))
