"""Build strictly pretrained Phase 8C architectures."""
from pathlib import Path
import hashlib
import sys
import json
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_large, swin_t
R=Path(__file__).resolve().parents[1]
W=R.parent
P8=W/'research_phase8b'
sys.dont_write_bytecode=True
sys.path.insert(0,str(P8/'scripts'))
import train as prior
from models import Classifier
LABELS=prior.LABELS

WEIGHTS={
 'Mobile':('mobile.pth','8738ca79','https://download.pytorch.org/models/mobilenet_v3_large-8738ca79.pth'),
 'DeiT':('deit.pth','a1311bcf','https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth'),
 'Swin':('swin.pth','704ceda3','https://download.pytorch.org/models/swin_t-704ceda3.pth')
}
RES=W/'research_trials/checkpoints/resnet18-f37072fd.pth'
CFG=json.loads((R/'configs/protocol.json').read_text())

class Patch(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Conv2d(3,192,16,stride=16)
    def forward(self,x):
        return self.proj(x).flatten(2).transpose(1,2)

class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(192,576)
        self.proj=nn.Linear(192,192)
    def forward(self,x):
        b,n,d=x.shape
        q,k,v=self.qkv(x).reshape(b,n,3,3,64).permute(2,0,3,1,4).unbind(0)
        return self.proj(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,d))

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(192,768)
        self.fc2=nn.Linear(768,192)
    def forward(self,x):
        return self.fc2(F.gelu(self.fc1(x)))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.LayerNorm(192,eps=1e-6)
        self.attn=Attn()
        self.norm2=nn.LayerNorm(192,eps=1e-6)
        self.mlp=MLP()
    def forward(self,x):
        a=x+self.attn(self.norm1(x))
        return a+self.mlp(self.norm2(a))

class DeiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed=Patch()
        self.cls_token=nn.Parameter(torch.zeros(1,1,192))
        self.pos_embed=nn.Parameter(torch.zeros(1,197,192))
        self.blocks=nn.Sequential(*(Block() for _ in range(12)))
        self.norm=nn.LayerNorm(192,eps=1e-6)
        self.head=nn.Linear(192,1000)
    def forward(self,x):
        tokens=self.patch_embed(x)
        z=torch.cat([self.cls_token.expand(len(x),-1,-1).to(tokens.dtype),tokens],1)+self.pos_embed.to(tokens.dtype)
        return self.head(self.norm(self.blocks(z))[:,0])

def fingerprint(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def weight(name):
    filename,prefix,url=WEIGHTS[name]
    p=R/'weights'/filename
    if not p.exists():raise FileNotFoundError(p)
    sha=fingerprint(p)
    if not sha.startswith(prefix):raise ValueError(f'{name} SHA-256 mismatch: {sha}')
    return p,sha

def model(name,seed,pretrained=True):
    if name in ('R18','M02'):
        return Classifier(name,seed)
    torch.manual_seed(seed)
    if name=='Mobile':
        m=mobilenet_v3_large()
    elif name=='Swin':
        m=swin_t()
    elif name=='DeiT':
        m=DeiT()
    else:raise ValueError(name)
    if pretrained:
        p,_=weight(name)
        state=torch.load(p,map_location='cpu',weights_only=True)
        m.load_state_dict(state['model'] if name=='DeiT' else state,strict=True)
    if name=='Mobile':
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,3)
    else:
        m.head=nn.Linear(m.head.in_features,3)
    return m
