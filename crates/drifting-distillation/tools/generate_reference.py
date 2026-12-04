#!/usr/bin/env python3
"""Export small numerical fixtures by executing the unmodified pinned upstream."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

PIN = '9615f037562c2ea57cf163381d7103bd01a778a2'

def payload(x):
    return {'shape': list(x.shape), 'values': x.detach().cpu().double().flatten().tolist()}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'tests/fixtures/core.json')
    args=parser.parse_args()
    actual=subprocess.check_output(['git','-C',str(args.upstream),'rev-parse','HEAD'],text=True).strip()
    if actual!=PIN: raise SystemExit(f'Expected upstream {PIN}, got {actual}')
    sys.path.insert(0,str(args.upstream.resolve()))
    import torch
    from src.distillation.drifting import single_feature_loss
    from src.pyramid.matmul_upsample import MatmulUpsample2D
    torch.set_num_threads(1)
    cases=[]
    for dtype in (torch.float32,torch.float64):
        for g,p,l,c,temps,identical in [(3,5,1,4,[.5],False),(3,5,3,4,[.25,1.],False),(1,2,2,3,[.5],False),(2,3,2,3,[.5],True)]:
            gen=torch.linspace(-.8,1.2,g*l*c,dtype=dtype).reshape(g*l,c)
            pos=torch.linspace(.7,-.6,p*l*c,dtype=dtype).reshape(p*l,c)
            if identical: gen.zero_();pos.zero_()
            gen.requires_grad_(True)
            out=single_feature_loss(gen,pos,g,p,tuple(temps));out[0].backward()
            cases.append({'kind':str(dtype).split('.')[1],'g':g,'p':p,'temps':temps,'generated':payload(gen),'positive':payload(pos),'loss':out[0].item(),'positive_magnitude':out[1].item(),'negative_magnitude':out[2].item(),'raw_field_rms':out[3].item(),'gradient':payload(gen.grad)})
    x=torch.arange(4,dtype=torch.float64).reshape(1,1,2,2).requires_grad_()
    a=torch.tensor([[.8,.2],[.5,.5],[.1,.9]],dtype=torch.float64)
    y=MatmulUpsample2D.apply(x,a);y.square().sum().backward()
    result={'upstream_commit':PIN,'torch':torch.__version__,'loss_cases':cases,'upsample':{'input':payload(x),'matrix':payload(a),'output':payload(y),'gradient':payload(x.grad)}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(f'Exported {len(cases)} upstream loss/gradient fixtures and custom-upsample fixture to {args.out}')

if __name__=='__main__': main()
