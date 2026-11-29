"""Run inference from archived strong checkpoints without touching prior artifacts."""
import csv
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18

R = Path(__file__).resolve().parents[1]
P4 = R.parent / 'research_phase4'
P5 = R.parent / 'research_phase5'
CLASSES = ('good', 'under', 'over')

def frozen_source(relative_path):
    mirrored = R/'manifests'/Path(relative_path).name
    return mirrored if mirrored.is_file() else P5/relative_path

def table(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def logits(model, images, device):
    mean = torch.tensor([.485,.456,.406], device=device)[None,:,None,None]
    sd = torch.tensor([.229,.224,.225], device=device)[None,:,None,None]
    with torch.inference_mode():
        return np.concatenate([
            model((torch.from_numpy(batch).to(device).permute(0,3,1,2).float()/255-mean)/sd).cpu().numpy()
            for batch in np.array_split(images, (len(images)+63)//64)
        ])

def main():
    started = time.perf_counter()
    real = table(P5/'manifests/frozen_real_risk.csv')
    previous = table(R.parent/'research_trials/manifests/official_development.csv')
    assert not ({r['image_id'] for r in real} & {r['image_id'] for r in previous})
    assert all('/train/' in r['relative_path'] for r in real)
    assert not ({r['decoded_sha256'] for r in real} & {r['decoded_sha256'] for r in previous})
    synthetic = json.loads((P5/'manifests/independent_synthetic.json').read_text())
    assert len({row['image_id'] for row in synthetic}) == 321
    assert all(row['partition']=='held_trajectory' for row in synthetic)
    rendered = []
    for row in synthetic:
        with Image.open(P5/row['image_path']) as image:
            rendered.append(np.asarray(image.convert('RGB').resize((128,128),Image.Resampling.BILINEAR)))
    images = np.concatenate([np.load(P5/'results/real_risk_pixels.npy'), np.stack(rendered)])
    old_pixels = np.load(R.parent/'research_trials/results/official_pixels.npy',mmap_mode='r')
    old_index = {row['image_id']:i for i,row in enumerate(previous)}
    fields = [(r['image_id'],r['extrusion_class'],r['pattern'],r['partition']) for r in real]
    fields += [(r['image_id'],r['nominal_class'],r['pattern'],'simulation') for r in synthetic]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for seed in (42,43,44):
        model = resnet18(num_classes=3).to(device).eval()
        path = P4/'checkpoints'/f'B06_{seed}.pt'
        state = torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        archived = table(P4/'results'/f'B06_{seed}_pred.csv')
        old_images = old_pixels[[old_index[row['image_id']] for row in archived]]
        with torch.autocast('cuda',dtype=torch.float16,enabled=device=='cuda'):
            restored = logits(model,old_images,device).argmax(1)
        agree = sum(CLASSES[p]==row['predicted'] for p,row in zip(restored,archived,strict=True))
        output = logits(model, images, device)
        rows = [dict(image_id=image_id,label=y,pattern=p,cohort=c,**dict(zip(CLASSES,z)))
                for (image_id,y,p,c),z in zip(fields,output,strict=True)]
        write(R/'results'/f'B06_{seed}_logits.csv', rows)
        print(f'Seed {seed}, checkpoint epoch {state["epoch"]}, {len(rows)} new logits, archive parity {agree}/{len(archived)}', flush=True)
    print(f'Inference only, {device}, {time.perf_counter()-started:.2f} seconds')

if __name__ == '__main__':
    main()
