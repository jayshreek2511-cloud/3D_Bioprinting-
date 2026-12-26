from common import *
import torch
from torchvision.models import mobilenet_v3_large,swin_t
from models import Mixer
torch.set_num_threads(4)
mobile=mobilenet_v3_large()
mw=W/'research_phase8c/weights/mobile.pth'
assert sha(mw)=='8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04'
mobile.load_state_dict(torch.load(mw,map_location='cpu',weights_only=True));mobile.eval()
with torch.inference_mode():feat=mobile.features(torch.zeros(2,3,224,224))
assert tuple(feat.shape)==(2,960,7,7)
tests=[]
for grid in [4,7]:
    for kind in ['static','attention']:
        m=Mixer(grid,kind)
        x=feat.clone().requires_grad_(True)
        y=m(x);y.square().mean().backward()
        assert x.grad is not None and m.proj.weight.grad is not None
        tests.append(dict(kind=kind,grid=grid,input=list(x.shape),output=list(y.shape),parameters=sum(p.numel() for p in m.parameters()),gradient_finite=bool(torch.isfinite(x.grad).all())))
s=swin_t();sw=W/'research_phase8c/weights/swin.pth'
assert sha(sw)=='704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b'
s.load_state_dict(torch.load(sw,map_location='cpu',weights_only=True))
dump(R/'limitation1/architecture_audit.json',dict(mobile_weight_sha256=sha(mw),swin_weight_sha256=sha(sw),checkpoint_loading='strict, no missing or unexpected keys',mobile_feature_shape=list(feat.shape),mobile_feature_parameters=sum(p.numel() for p in mobile.features.parameters()),swin_first_stage_parameters=sum(p.numel() for p in s.features[1].parameters()),projection='960 to 96 for Swin blocks; 960 to 128 for mixer',position='Learned positional embeddings in new mixer; relative position bias in original Swin blocks',forward_gradient_tests=tests,warning='Phase 13 implementation not found; new implementations are separate.'))
from collections import Counter
rs=[]
for name in ['real_fit','synthetic_fit','synthetic_dev','validation','calibration','evaluation']:
    c=Counter((r['domain'],r['pattern'],r['extrusion_class']) for r in rows(R/f'{name}_roster.csv'))
    rs.extend(dict(partition=name,domain=k[0],pattern=k[1],quality=k[2],n=v) for k,v in sorted(c.items()))
table(R/'partition_distribution.csv',rs)
