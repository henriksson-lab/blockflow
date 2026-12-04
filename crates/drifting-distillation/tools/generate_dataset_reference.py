#!/usr/bin/env python3
"""Create small image/preprocessing fixtures using pinned upstream ClassFolder."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

PIN='9615f037562c2ea57cf163381d7103bd01a778a2'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'tests/fixtures/dataset')
    parser.add_argument('--image-root',type=Path,help='Export an existing ImageFolder class instead of generating fixtures')
    parser.add_argument('--class-index',type=int,default=0)
    parser.add_argument('--batch-out',type=Path)
    parser.add_argument('--batch-res',type=int,default=256)
    parser.add_argument('--batch-limit',type=int)

    args=parser.parse_args()
    actual=subprocess.check_output(['git','-C',str(args.upstream),'rev-parse','HEAD'],text=True).strip()
    if actual != PIN: raise SystemExit(f'Expected {PIN}, got {actual}')
    sys.path.insert(0,str(args.upstream.resolve()))
    import numpy as np
    import PIL
    from PIL import Image
    import torch
    import torchvision
    from src.datasets import ClassFolder
    if args.image_root is not None:
        if args.batch_out is None or args.batch_out.suffix != '.npy':
            raise SystemExit('--image-root requires --batch-out ending in .npy')
        ds=ClassFolder(str(args.image_root),args.class_index,res=args.batch_res)
        count=len(ds) if args.batch_limit is None else min(args.batch_limit,len(ds))
        if count < 1: raise SystemExit('Selected class must contain at least one image')
        batch=torch.stack([ds[index][0] for index in range(count)])
        args.batch_out.parent.mkdir(parents=True,exist_ok=True)
        np.save(args.batch_out,batch.numpy(),allow_pickle=False)
        manifest={'upstream_commit':PIN,'torch':torch.__version__,'torchvision':torchvision.__version__,
                  'pillow':PIL.__version__,'class_index':args.class_index,'shape':list(batch.shape),
                  'preprocessing':'Upstream ClassFolder RGB conversion, Resize and CenterCrop only; extractor/real augmentation not yet applied',
                  'array_sha256':hashlib.sha256(args.batch_out.read_bytes()).hexdigest(),
                  'inputs':[{'path':str(Path(path).resolve()),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()} for path in ds.paths[:count]]}
        args.batch_out.with_suffix('.npy.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(f'Exported {count} upstream-preprocessed images to {args.batch_out}')
        return
    if args.batch_out is not None:
        raise SystemExit('--batch-out requires --image-root')
    root=args.out/'images'
    (root/'a_patterns').mkdir(parents=True,exist_ok=True)
    (root/'z_more').mkdir(parents=True,exist_ok=True)
    cases=[]
    specifications=[('01_landscape.png',17,9,'RGB'),('02_portrait.PNG',8,13,'RGB'),('03_tiny.png',2,3,'RGB'),('04_square.png',11,11,'RGB'),('05_gray.png',9,6,'L'),('06_alpha.png',6,9,'RGBA'),('07_wide.png',41,7,'RGB'),('08_u16.png',7,8,'I;16')]
    for name,w,h,mode in specifications:
        if mode=='I;16':
            data=np.fromfunction(lambda y,x:(x*71+y*113)%600,(h,w),dtype=int).astype(np.uint16)
        elif mode=='L':
            data=np.fromfunction(lambda y,x:(x*31+y*17)%256,(h,w),dtype=int).astype(np.uint8)
        else:
            channels=4 if mode=='RGBA' else 3
            data=np.fromfunction(lambda y,x,c:(x*29+y*47+c*83+x*y*3)%256,(h,w,channels),dtype=int).astype(np.uint8)
        image=Image.fromarray(data)
        if mode=='RGBA': assert image.mode=='RGBA'
        image.save(root/'a_patterns'/name)
    # Same fixture exercises stable lexical class ordering and non-image ignore.
    Image.new('RGB',(5,7),(9,20,41)).save(root/'z_more'/'sample.png')
    (root/'a_patterns'/'ignored.txt').write_text('not an image')
    for res in (1,4,7,12,24):
        ds=ClassFolder(str(root),0,res=res)
        for index,path in enumerate(ds.paths):
            tensor,label=ds[index]
            cases.append({'filename':Path(path).name,'res':res,'shape':list(tensor.shape),'values':(tensor*255).round().to(torch.uint8).flatten().tolist(),'label':label})
    result={'upstream_commit':PIN,'torch':torch.__version__,'torchvision':torchvision.__version__,'pillow':PIL.__version__,'class_names':['a_patterns','z_more'],'cases':cases}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'reference.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'Wrote {len(cases)} exact preprocessing cases to {args.out}')

if __name__=='__main__':main()
