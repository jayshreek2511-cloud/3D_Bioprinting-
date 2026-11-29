"""Build matched diagnostic views for the fixed official-train development trial."""
import csv, json
from pathlib import Path
import cv2 as cv
import numpy as np
R=Path(__file__).resolve().parents[1]
pixels=np.load(R/'results/official_pixels.npy')
out={name:np.empty_like(pixels) for name in ('D02','D03','D04','D05','D06')}
cx=cy=64
counts={'detector':0,'neutral_background_patches':0}
for i,rgb in enumerate(pixels):
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    out['D02'][i]=gray[:,:,None]
    out['D03'][i]=cv.Canny(gray,55,110)[:,:,None]
    blur=cv.GaussianBlur(gray,(7,7),1.6)
    circles=cv.HoughCircles(blur,cv.HOUGH_GRADIENT,1.2,16,param1=95,param2=20,minRadius=5,maxRadius=33)
    c=[] if circles is None else [(float(x),float(y)) for x,y,_ in circles[0] if np.hypot(x-64,y-64)<=24]
    x,y=min(c,key=lambda p:np.hypot(p[0]-64,p[1]-64)) if c else (64,64)
    counts['detector']+=bool(c)
    out['D04'][i]=cv.resize(cv.getRectSubPix(rgb,(88,88),(x,y)),(128,128),interpolation=cv.INTER_LINEAR)
    # Same fixed disk for all inputs avoids directly encoding detector size.
    disk=np.zeros(gray.shape,np.uint8)
    cv.circle(disk,(64,64),30,1,-1)
    cut=rgb.copy()
    cut[disk>0]=127
    out['D05'][i]=cut
    # Fixed-position background patches with independent eligibility gate. A fixed output
    # canvas avoids direct boundary-shape artifacts from inpainting a material mask.
    hsv=cv.cvtColor(rgb,cv.COLOR_RGB2HSV)
    background=np.full_like(rgb,127)
    for a,b in ((0,0),(0,96),(96,0),(96,96)):
        patch=rgb[a:a+32,b:b+32]
        sat=hsv[a:a+32,b:b+32,1]
        if np.percentile(sat,95)<70:
            background[a:a+32,b:b+32]=patch
            counts['neutral_background_patches']+=1
    out['D06'][i]=background
for model,data in out.items():
    np.save(R/f'results/{model}_pixels.npy',data)
(R/'results/diagnostic_preprocessing.json').write_text(json.dumps(counts,indent=2))
print(counts)
