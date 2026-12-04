#!/usr/bin/env python3
"""Export frozen upstream image encoders without discarding input gradients.

Artifacts and large validation tensors belong outside the source tree. Example:
  python tools/export_encoder.py --upstream /path/to/pinned/upstream \
    --backbone resnet18 --mode cls_grid2 --native-resnet --out /tmp/resnet18.safetensors
TorchScript exports are compatibility artifacts, not Python runtime callbacks.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PIN='9615f037562c2ea57cf163381d7103bd01a778a2'

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for data in iter(lambda:stream.read(1024*1024),b''):h.update(data)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--toy-fixture',action='store_true',help='Write a tiny differentiable encoder and JSON oracle for offline tests')
    parser.add_argument('--backbone',default='resnet18')
    parser.add_argument('--mode',default='cls')
    parser.add_argument('--standardize',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--native-resnet',action='store_true')
    parser.add_argument('--weights-checkpoint',type=Path,help='ResNet state_dict or {model: state_dict}; classifier rows must follow your dataset folder order')
    parser.add_argument('--random-weights',action='store_true',help='Test fixture only: seeded random ResNet-18, never a pretrained benchmark')
    parser.add_argument('--cache-dir',type=Path)
    parser.add_argument('--fixture-out',type=Path,help='Save reference features/input gradient and fixture metadata here')
    parser.add_argument('--input-size',type=int,default=224)
    parser.add_argument('--seed',type=int,default=17)
    args=parser.parse_args()
    actual=subprocess.check_output(['git','-C',str(args.upstream),'rev-parse','HEAD'],text=True).strip()
    if actual!=PIN:raise SystemExit(f'Expected upstream {PIN}, got {actual}')
    if args.cache_dir:os.environ['TORCH_HOME']=str(args.cache_dir)
    sys.path.insert(0,str(args.upstream.resolve()))
    import torch
    import torchvision
    from safetensors.torch import save_file
    from src.extractors.image.resnet_extractor import ResNetFeatureExtractor
    from src.extractors import get_extractor
    if torch.__version__.split('+')[0]!='2.10.0':raise SystemExit(f'Expected torch2.10.0, got {torch.__version__}')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    standardize=args.backbone=='resnet18' if args.standardize is None else args.standardize
    if args.toy_fixture:
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv=torch.nn.Conv2d(3,4,3,stride=2,padding=1)
                with torch.no_grad():
                    self.conv.weight.copy_(torch.sin(torch.arange(108).reshape(4,3,3,3)*.17)*.1)
                    self.conv.bias.copy_(torch.tensor([.1,.2,.3,.4]))
                for parameter in self.parameters():parameter.requires_grad_(False)
            def forward(self,images):
                mean=images.new_tensor([.485,.456,.406]).reshape(1,3,1,1)
                std=images.new_tensor([.229,.224,.225]).reshape(1,3,1,1)
                y=self.conv((images-mean)/std).relu()
                return y.mean((2,3)),y.permute(0,2,3,1).reshape(-1,4)
        model=Toy().eval()
        x=torch.linspace(.03,.97,2*3*8*8).reshape(2,3,8,8).requires_grad_()
        values=model(x)
        sum(v.square().mean()*(i+1) for i,v in enumerate(values)).backward()
        args.out.parent.mkdir(parents=True,exist_ok=True)
        torch.jit.save(torch.jit.trace(model,x.detach(),check_trace=True),str(args.out))
        def array(t):return {'shape':list(t.shape),'values':t.detach().double().flatten().tolist()}
        manifest={'schema_version':1,'upstream_commit':PIN,'artifact_kind':'torchscript','artifact_sha256':digest(args.out),'backbone':'fixture-conv','mode':'fixture','standardize':False,'feature_names':['cls','grid'],'input_channels':3,'input_size':8,'normalization_owned':True,'weights_source':'deterministic-gradient-fixture-not-a-trained-encoder','torch_version':torch.__version__}
        fixture={'manifest':manifest,'input':array(x),'features':[{ 'name':name,'values':array(t)} for name,t in zip(manifest['feature_names'],values)],'input_gradient':array(x.grad)}
        Path(str(args.out)+'.json').write_text(json.dumps(manifest,indent=2)+'\n')
        (args.out.parent/'encoder.json').write_text(json.dumps(fixture,indent=2)+'\n')
        print('Wrote offline encoder fixture:',args.out)
        return
    if args.backbone=='resnet18':
        if args.weights_checkpoint:
            if args.random_weights:raise SystemExit('--weights-checkpoint and --random-weights are mutually exclusive')
            state=torch.load(args.weights_checkpoint,map_location='cpu',weights_only=True)
            state=state.get('model',state)
            fc=state.get('fc.weight')
            if fc is None or fc.ndim!=2 or fc.shape[0]<=0 or fc.shape[1]!=512:
                raise SystemExit('Checkpoint requires fc.weight with shape [classes>0,512]')
            backbone=torchvision.models.resnet18(weights=None,num_classes=fc.shape[0]).eval()
            backbone.load_state_dict(state,strict=True)
        else:
            weights=None if args.random_weights else torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            backbone=torchvision.models.resnet18(weights=weights).eval()
        extractor=ResNetFeatureExtractor(backbone,mode=args.mode,standardize=standardize)
        weights_source=f'torchvision:resnet18:{"random-seed-"+str(args.seed) if args.random_weights else "IMAGENET1K_V1"}'
        if args.weights_checkpoint:weights_source=f'checkpoint:sha256:{digest(args.weights_checkpoint)}'
    else:
        if args.weights_checkpoint:raise SystemExit('--weights-checkpoint requires --backbone resnet18')
        if args.random_weights:raise SystemExit('--random-weights is only for the ResNet-18 fixture')
        extractor=get_extractor(args.backbone,mode=args.mode,standardize=standardize,compile=False)
        weights_source=f'upstream:{args.backbone}'
    extractor.eval()
    for p in extractor.parameters():p.requires_grad_(False)
    # Test gradient flow before writing an artifact. This intentionally does not
    # use inference_mode/no_grad or optimize_for_inference.
    x=torch.linspace(.03,.97,3*args.input_size**2).reshape(1,3,args.input_size,args.input_size).requires_grad_()
    features=extractor(x)
    def probe_loss(values):
        # A directional VJP remains meaningful even after LayerNorm, whose
        # squared norm is almost constant and gives a weak gradient check.
        return sum((v * torch.sin(torch.arange(v.numel(),device=v.device,dtype=v.dtype).reshape(v.shape)*.017)).mean()*(i+1) for i,v in enumerate(values))
    loss=probe_loss(features.values())
    loss.backward()
    if x.grad is None or not torch.isfinite(x.grad).all() or not x.grad.abs().max()>0:
        raise RuntimeError('Encoder does not retain a finite nonzero input gradient')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.native_resnet:
        if args.backbone!='resnet18':raise SystemExit('--native-resnet requires --backbone resnet18')
        save_file({k:v.detach().cpu().contiguous() for k,v in backbone.state_dict().items()},str(args.out))
        artifact_kind='native-resnet18'
    else:
        class OrderedFeatures(torch.nn.Module):
            def __init__(self,model):super().__init__();self.model=model
            def forward(self,images):return tuple(self.model(images).values())
        wrapper=OrderedFeatures(extractor).eval()
        traced=torch.jit.trace(wrapper,x.detach(),strict=True,check_trace=True)
        # An unoptimized training-capable graph retains an input VJP.
        probe=x.detach().clone().requires_grad_()
        outputs=traced(probe)
        probe_loss(outputs).backward()
        torch.testing.assert_close(probe.grad,x.grad,atol=2e-6,rtol=2e-5)
        torch.jit.save(traced,str(args.out))
        artifact_kind='torchscript'
    manifest={'schema_version':1,'upstream_commit':PIN,'artifact_kind':artifact_kind,'artifact_sha256':digest(args.out),'backbone':args.backbone,'mode':args.mode,'standardize':standardize,'feature_names':list(features),'input_channels':3,'input_size':args.input_size,'normalization_owned':True,'weights_source':weights_source,'torch_version':torch.__version__}
    Path(str(args.out)+'.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if args.fixture_out:
        args.fixture_out.mkdir(parents=True,exist_ok=True)
        tensors={'input':x.detach(),'input_gradient':x.grad.detach()}
        if args.backbone=='resnet18':
            from src.extractors.image._utils import imagenet_norm
            with torch.no_grad():tensors['logits']=backbone(imagenet_norm(x.detach())).contiguous()
        tensors.update({f'feature.{name}':v.detach().cpu().contiguous() for name,v in features.items()})
        save_file(tensors,str(args.fixture_out/'reference.safetensors'))
        fixture=dict(manifest,artifact=str(args.out.resolve()),reference_sha256=digest(args.fixture_out/'reference.safetensors'))
        (args.fixture_out/'fixture.json').write_text(json.dumps(fixture,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
