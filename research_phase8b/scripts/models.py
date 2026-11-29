"""Shared intermediate feature map and strictly static token-mixing controls."""
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

R=Path(__file__).resolve().parents[1]
W=R.parent
MODEL_NAMES=('M01','M02','M03','M04','M05','R18')
LABELS=('good','under','over')

def backbone(seed):
    torch.manual_seed(seed)
    p=W/'research_trials/checkpoints/resnet18-f37072fd.pth'
    if hashlib.sha256(p.read_bytes()).hexdigest()!='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec':
        raise ValueError('Pretrained backbone checksum mismatch')
    net=resnet18()
    net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
    return net

class StaticMix(nn.Module):
    def __init__(self,g,d=128,heads=4):
        super().__init__()
        self.g=g
        self.heads=heads
        self.value=nn.Linear(d,d)
        self.out=nn.Linear(d,d)
        self.row=nn.Parameter(torch.eye(g).repeat(heads,1,1)*.25)
        self.col=nn.Parameter(torch.eye(g).repeat(heads,1,1)*.25)
        h=round((2*d*d+2*d-2*heads*g*g-d)/(2*d+1))
        self.channel=nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,d))
    def forward(self,x,grid=None):
        n,l,d=x.shape
        g=self.g if grid is None else grid
        v=self.value(x).reshape(n,g,g,self.heads,d//self.heads).permute(0,3,1,2,4)
        row,col=self.row,self.col
        if g!=self.g:
            row=F.interpolate(row[:,None],size=(g,g),mode='bilinear',align_corners=False)[:,0]
            col=F.interpolate(col[:,None],size=(g,g),mode='bilinear',align_corners=False)[:,0]
        a=torch.einsum('hij,bhjkc->bhikc',row.softmax(-1),v)
        a=torch.einsum('hij,bhkjc->bhkic',col.softmax(-1),a)
        s=self.out(a.permute(0,2,3,1,4).reshape(n,l,d))
        return s+self.channel(x)

class SpatialHead(nn.Module):
    def __init__(self,g,attention):
        super().__init__()
        self.g=g
        self.project=nn.Linear(256,128)
        self.pos=nn.Parameter(torch.zeros(1,g*g,128))
        self.norm1=nn.LayerNorm(128)
        self.norm2=nn.LayerNorm(128)
        self.dropout=nn.Dropout(.1)
        self.attention=attention
        self.ffn=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,128))
        self.readout=nn.Linear(128,3)
        self.mix=nn.MultiheadAttention(128,4,dropout=.1,batch_first=True) if attention else StaticMix(g)
    def tokenize(self,feature):
        if self.g!=14:
            feature=F.adaptive_avg_pool2d(feature,(self.g,self.g))
        return feature.flatten(2).transpose(1,2)
    def forward(self,feature):
        x=self.project(self.tokenize(feature))+self.pos
        z=self.norm1(x)
        z=self.mix(z,z,z,need_weights=False)[0] if self.attention else self.mix(z)
        x=x+self.dropout(z)
        x=x+self.dropout(self.ffn(self.norm2(x)))
        return self.readout(x.mean(1))

class FusionHead(SpatialHead):
    """Use a single mixer and position table at both spatial scales."""
    def __init__(self,attention):
        super().__init__(14,attention)

    def branch(self,feature,g,pos):
        x=self.project(feature.flatten(2).transpose(1,2))+pos
        z=self.norm1(x)
        z=self.mix(z,z,z,need_weights=False)[0] if self.attention else self.mix(z,g)
        x=x+self.dropout(z)
        return (x+self.dropout(self.ffn(self.norm2(x)))).mean(1)

    def forward(self,feature):
        fine=self.branch(feature,14,self.pos)
        pos=F.adaptive_avg_pool2d(self.pos.transpose(1,2).reshape(1,128,14,14),(4,4)).flatten(2).transpose(1,2)
        coarse=self.branch(F.adaptive_avg_pool2d(feature,(4,4)),4,pos)
        return self.readout((fine+coarse)/2)

class Classifier(nn.Module):
    def __init__(self,name,seed):
        super().__init__()
        m=backbone(seed)
        self.stem=nn.Sequential(m.conv1,m.bn1,m.relu,m.maxpool,m.layer1,m.layer2,m.layer3)
        if name=='R18':
            self.deep=m.layer4
            self.head=nn.Linear(512,3)
        elif name=='M01':
            self.deep=nn.Identity()
            self.head=nn.Linear(256,3)
        elif name in ('F01','F02'):
            self.deep=nn.Identity()
            self.head=FusionHead(name=='F01')
        else:
            g=4 if name in ('M02','M04') else 14
            self.deep=nn.Identity()
            self.head=SpatialHead(g,name in ('M02','M03'))
    def forward(self,x):
        z=self.deep(self.stem(x))
        return self.head(z if isinstance(self.head,SpatialHead) else z.mean((2,3)))
