#!/usr/bin/env python3
"""Short full-loop oracle; upstream algorithm, small frozen fixture encoder."""
import argparse,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--upstream',type=Path,required=True);a=p.parse_args()
pin='9615f037562c2ea57cf163381d7103bd01a778a2'
assert subprocess.check_output(['git','-C',str(a.upstream),'rev-parse','HEAD'],text=True).strip()==pin
sys.path.insert(0,str(a.upstream.resolve()))
import torch
from src.distillation.drifting import drifting_loss,single_feature_loss
from src.pyramid import ImagePyramid
from src.augmentation import build_aug
root=Path(__file__).resolve().parents[1];torch.set_num_threads(1)
model=torch.jit.load(str(root/'tests/fixtures/encoder.pt')).eval()
def encoder(x): return dict(zip(('cls','grid'),model(x)))
real=torch.linspace(.01,.99,3*3*8*8).reshape(3,3,8,8)
with torch.no_grad(): pos=encoder(real)
torch.manual_seed(713)
syn=ImagePyramid(num_images=2,syn_res=8,start_res=2,lr=.001,device='cpu')
aug=build_aug('standard',8)
records=[]
for step in range(4):
 x=aug(syn.get_data().repeat(2,1,1,1))
 loss,*_=drifting_loss(x,encoder,pos,lambda *args:single_feature_loss(*args,temps=(.5,)))
 syn.optimizer.zero_grad();loss.backward();syn.optimizer.step()
 if (step+1)%2==0:syn.extend_pyramid()
 records.append(dict(loss=loss.item(),images=syn.get_data().detach().flatten().tolist()))
(root/'tests/fixtures/trajectory.json').write_text(json.dumps(dict(upstream_commit=pin,torch=torch.__version__,records=records),indent=2)+'\n')
# Entry-point reference includes the DataLoader iterator's CPU base-seed draw.
from src.datasets import ClassFolder
from torch.utils.data import DataLoader
torch.manual_seed(713)
ds=ClassFolder(str(root/'tests/fixtures/initialization_images'),0,res=10)
parts={}
with torch.no_grad():
 for imgs,_ in DataLoader(ds,batch_size=2,shuffle=False,num_workers=0):
  for key,value in encoder(build_aug('none',8)(imgs)).items():parts.setdefault(key,[]).append(value)
pos={key:torch.cat(value) for key,value in parts.items()}
syn=ImagePyramid(num_images=2,syn_res=8,start_res=2,lr=.001,device='cpu')
for step in range(4):
 x=aug(syn.get_data().repeat(2,1,1,1))
 loss,*_=drifting_loss(x,encoder,pos,lambda *args:single_feature_loss(*args,temps=(.5,)))
 syn.optimizer.zero_grad();loss.backward();syn.optimizer.step()
 if (step+1)%2==0:syn.extend_pyramid()
(root/'tests/fixtures/cli-trajectory.json').write_text(json.dumps(dict(upstream_commit=pin,images=syn.get_data().detach().flatten().tolist()),indent=2)+'\n')
