#!/usr/bin/env python3
"""Capture unmodified upstream RDED selection with deterministic image/teacher inputs."""
import argparse,json,subprocess,sys
from pathlib import Path
PIN='9615f037562c2ea57cf163381d7103bd01a778a2'
def main():
 p=argparse.ArgumentParser();p.add_argument('--upstream',type=Path,required=True);a=p.parse_args()
 assert subprocess.check_output(['git','-C',str(a.upstream),'rev-parse','HEAD'],text=True).strip()==PIN
 sys.path.insert(0,str(a.upstream.resolve()))
 import torch
 from PIL import Image
 from src.distillation.rded_init import rded_select
 root=Path(__file__).resolve().parents[1]/'tests/fixtures/initialization_images'
 for cls,dims in [('a',[(13,9),(3,95),(1,200),(12,12)]),('b',[(1,200)])]:
  directory=root/cls;directory.mkdir(parents=True,exist_ok=True)
  for k,(w,h) in enumerate(dims):
   image=Image.new('RGB',(w,h));image.putdata([((x*17+y*7+k*51)%256,(x*3+y*29+k*23)%256,(x*37+y*13+k*9)%256) for y in range(h) for x in range(w)]);image.save(directory/f'{k}.png')
 class Teacher(torch.nn.Module):
  def forward(self,x):
   c=x.mean((2,3))
   return torch.stack([c[:,0]-c[:,2],c[:,1]*.7+c[:,2]*.1,-c[:,0]*.3],1)
 cases=[]
 for cls,seed,ipc,mipc in [(0,11,2,4),(0,17,3,3),(1,19,2,4)]:
  output=rded_select(str(root),cls,ipc,Teacher(),'cpu',seed=seed,mipc=mipc,num_crop=3,size=8,batch_size=3)
  cases.append({'class_idx':cls,'seed':seed,'ipc':ipc,'mipc':mipc,'num_crop':3,'size':8,'batch_size':3,'output':{'shape':list(output.shape),'values':output.double().flatten().tolist()}})
 out=root.parent/'initialization.json';out.write_text(json.dumps({'upstream_commit':PIN,'cases':cases},indent=2)+'\n');print('Saved',out)
if __name__=='__main__':main()
