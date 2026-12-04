#!/usr/bin/env python3
"""Pinned upstream loss/gradient oracle under CUDA autocast."""
import json,sys,torch,argparse,subprocess
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument("--upstream",type=Path,required=True)
parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"tests/fixtures/cuda.json")
args=parser.parse_args()
pin="9615f037562c2ea57cf163381d7103bd01a778a2"
assert subprocess.check_output(["git","-C",str(args.upstream),"rev-parse","HEAD"],text=True).strip()==pin
sys.path.insert(0,str(args.upstream.resolve()))
from src.distillation.drifting import single_feature_loss
cases=[]
for kind in (torch.float32,torch.float16):
 for locs in (1,3):
  g,p,c=4,7,16
  x=torch.linspace(-.8,1.2,g*locs*c,device='cuda',dtype=kind).reshape(g*locs,c).requires_grad_()
  y=torch.linspace(.7,-.6,p*locs*c,device='cuda',dtype=kind).reshape(p*locs,c)
  with torch.autocast('cuda',dtype=torch.float16): o=single_feature_loss(x,y,g,p,(.25,1.))
  o[0].backward()
  cases.append(dict(kind=str(kind).split('.')[1],locs=locs,metrics=[v.item() for v in o],gradient=x.grad.cpu().double().flatten().tolist()))
json.dump(dict(upstream_commit='9615f037562c2ea57cf163381d7103bd01a778a2',torch=torch.__version__,cases=cases),args.out.open('w'),indent=2)
