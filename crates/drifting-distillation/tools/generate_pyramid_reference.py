#!/usr/bin/env python3
"""Capture unmodified pinned image/pixel pyramid values, gradients and Adam."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
PIN='9615f037562c2ea57cf163381d7103bd01a778a2'
def payload(x):
    return {'shape':list(x.shape),'values':x.detach().cpu().double().flatten().tolist()}
def state(p):
    return [payload(x) for x in p.pyramid]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--upstream',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'tests/fixtures/pyramid.json')
    a=ap.parse_args()
    assert subprocess.check_output(['git','-C',str(a.upstream),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(a.upstream.resolve()))
    import torch
    from src.pyramid.image_pyramid import ImagePyramid,linear_decorrelate_color
    from src.pyramid.pixel_parameterization import PixelParameterization
    torch.set_num_threads(1)
    cases=[]
    for tileable in (False,True):
      for init in ('noise','zero'):
        torch.manual_seed(194)
        p=ImagePyramid(2,syn_res=8,start_res=2,lr=.003,init_mode=init,tileable=tileable,device='cpu')
        initialized=state(p)
        next_random=payload(torch.randn(5))
        # Deterministic nonzero levels exercise the zero-mode growth rule too.
        with torch.no_grad():
          for i,x in enumerate(p.pyramid):
            x.copy_(torch.linspace(-.3+i*.07,.4+i*.07,x.numel()).reshape_as(x))
        before=state(p)
        output=p.decode_pyramid()
        weights=torch.linspace(.2,1.3,output.numel()).reshape_as(output)
        (output*weights).mean().backward()
        gradients=[payload(x.grad) for x in p.pyramid]
        p.optimizer.step()
        after=state(p)
        moments=[{'first':payload(p.optimizer.state[x]['exp_avg']),'second':payload(p.optimizer.state[x]['exp_avg_sq']),'step':p.optimizer.state[x]['step'].item()} for x in p.pyramid]
        torch.manual_seed(53)
        p.extend_pyramid()
        grown=state(p)
        grow_output=p.decode_pyramid()
        cases.append({'tileable':tileable,'init_mode':init,'initialized':initialized,'next_random':next_random,'before':before,'output':payload(output),'weights':payload(weights),'gradients':gradients,'after_adam':after,'moments':moments,'grown':grown,'grown_output':payload(grow_output),'growth_state_empty':len(p.optimizer.state)==0})
    pixels=[]
    for decorrelate in (False,True):
      torch.manual_seed(91)
      p=PixelParameterization(2,syn_res=4,lr=.002,decorrelate_color=decorrelate,device='cpu',init_std=.5)
      initial=payload(p.pixels)
      output=p.get_data()
      output.square().mean().backward();gradient=payload(p.pixels.grad)
      p.optimizer.step()
      pixels.append({'decorrelate_color':decorrelate,'initial':initial,'output':payload(output),'gradient':gradient,'after_adam':payload(p.pixels)})
    # Two successive updates verify Adam bias correction and moment continuity.
    parameter=torch.tensor([-.3,.2,.7],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([parameter],lr=.004)
    adam=[]
    for gradient in (torch.tensor([.7,-.2,.1],dtype=torch.float64),torch.tensor([-.3,.6,.9],dtype=torch.float64)):
      parameter.grad=gradient.clone();opt.step()
      adam.append({'gradient':payload(gradient),'parameter':payload(parameter),'first':payload(opt.state[parameter]['exp_avg']),'second':payload(opt.state[parameter]['exp_avg_sq'])})
    result={'upstream_commit':PIN,'torch':torch.__version__,'pyramid_cases':cases,'pixel_cases':pixels,'adam_steps':adam}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print('Saved',a.out)
if __name__=='__main__':main()
