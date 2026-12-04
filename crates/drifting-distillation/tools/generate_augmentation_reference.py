#!/usr/bin/env python3
"""Record unchanged upstream image augmentation outputs, input gradients and RNG draws."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

PIN = '9615f037562c2ea57cf163381d7103bd01a778a2'

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--upstream', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'tests/fixtures/augmentation.json')
    args = ap.parse_args()
    actual = subprocess.check_output(['git', '-C', str(args.upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != PIN:
        raise SystemExit(f'Expected {PIN}, got {actual}')
    sys.path.insert(0, str(args.upstream.resolve()))
    import torch
    from src.augmentation import build_aug
    torch.set_num_threads(1)
    def payload(t):
        return dict(shape=list(t.shape), values=t.detach().cpu().flatten().tolist())
    cases = []
    specifications = [('none', 1, 1, 7, 9, 4, 0, (.08, 1.), (.75, 4/3)),
                      ('resize', 1, 2, 7, 9, 4, 0, (.08, 1.), (.75, 4/3)),
                      ('resize', 1, 1, 3, 5, 7, 0, (.08, 1.), (.75, 4/3))]
    for seed in (2, 5, 13):
        specifications.append(('standard', 1, 2, 6, 8, 4, seed, (.08, 1.), (.75, 4/3)))
    specifications.extend([('standard', 3, 2, 6, 8, 5, 31, (.2, .65), (.6, 1.6)),
                           ('standard', 2, 1, 5, 7, 4, 71, (1., 1.), (2., 2.))])
    for name, b, c, h, w, res, seed, scale, ratio in specifications:
        images = torch.linspace(-.4, 1.3, b*c*h*w).reshape(b,c,h,w).requires_grad_(True)
        draws, noise_draws = [], []
        rand, randn_like = torch.rand, torch.randn_like
        def record_rand(*a, **kw):
            result = rand(*a, **kw); draws.append(result.detach().clone()); return result
        def record_noise(*a, **kw):
            result = randn_like(*a, **kw); noise_draws.append(result.detach().clone()); return result
        torch.manual_seed(seed)
        with patch.object(torch, 'rand', record_rand), patch.object(torch, 'randn_like', record_noise):
            output = build_aug(name, res, noise_std=.17, scale=scale, ratio=ratio)(images)
        weights = torch.linspace(-.3, .7, output.numel()).reshape_as(output)
        (output*weights).sum().backward()
        case = dict(name=name, seed=seed, input=payload(images), output=payload(output), weights=payload(weights), gradient=payload(images.grad),
                    options=dict(crop_res=res, noise_std=.17, min_crop=scale[0], max_crop=scale[1], min_ratio=ratio[0], max_ratio=ratio[1]))
        if name == 'standard':
            assert len(draws) == 3
            case['draws'] = dict(flip=payload((draws[0]<.5).float()), crop_random=payload(draws[1]), apply_noise=payload((draws[2]<.5).float()), noise=payload(noise_draws[0]*.17) if noise_draws else None)
        cases.append(case)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(upstream_commit=PIN, torch=torch.__version__, cases=cases), indent=2)+'\n')
    print(f'Wrote {len(cases)} cases to {args.out}')
    for case in cases:
        if case['name'] == 'standard': print(case['seed'], case['draws']['flip']['values'], case['draws']['apply_noise']['values'])

if __name__ == '__main__':
    main()
