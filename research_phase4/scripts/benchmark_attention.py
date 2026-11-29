"""Benchmark model-only inference on an identical 64-image tensor."""
import json,time
import numpy as np
import torch
from controlled_learning import ROOT,Network,DEVICE,official,normal_batch

rows,x,y=official()
dev=[i for i,r in enumerate(rows) if r['partition']=='development' and r['domain']=='real'][:64]
inp=normal_batch(x[dev])
pat=torch.tensor([int(rows[i]['pattern']=='infill') for i in dev],device=DEVICE)
results={}
for code in ('H01','H02','H03'):
    net=Network(code).to(DEVICE).eval()
    ck=ROOT/'checkpoints'/f'{code}_synthetic_0.1_42.pt'
    net.load_state_dict(torch.load(ck,map_location=DEVICE,weights_only=True)['state'])
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        for _ in range(25):
            net(inp,pat)
        torch.cuda.synchronize()
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        blocks=[]
        for _ in range(6):
            start.record()
            for _ in range(40):
                net(inp,pat)
            end.record()
            end.synchronize()
            blocks.append(start.elapsed_time(end)/40)
    results[code]=dict(batch=64,cuda_ms_per_batch_median=float(np.median(blocks)),
                       cuda_ms_per_batch_each=blocks,precision='FP16 autocast',seed_checkpoint=42)
(ROOT/'results/attention_inference.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
