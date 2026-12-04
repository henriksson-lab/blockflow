#!/usr/bin/env python3
"""Reproducible real-image benchmark using unchanged pinned upstream components.

prepare creates a canonical RGB PNG subset of the official Imagenette archive;
run measures upstream eager or torch.compile execution; evaluate scores an NCHW
.npy synthetic bank with the same held-out feature evaluator. Nothing here trains
an external evaluation classifier or claims downstream generalization quality.
Upstream-derived optimization assembly is MIT; see LICENSE-UPSTREAM.
"""
import argparse
from contextlib import nullcontext
import functools
import hashlib
import io
import json
import math
import platform
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import tarfile
import time
import urllib.request

PIN = '9615f037562c2ea57cf163381d7103bd01a778a2'
URL = 'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(args):
    from PIL import Image, __version__ as pillow_version
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, args.archive)
    records = []
    with tarfile.open(args.archive, 'r:gz') as archive:
        members = [m for m in archive.getmembers() if m.isfile() and Path(m.name).suffix.lower() in ('.jpg', '.jpeg', '.png')]
        classes = sorted({Path(m.name).parts[2] for m in members if len(Path(m.name).parts) == 4 and Path(m.name).parts[1] == 'train'})[:args.classes]
        for split, limit in [('train', args.train_count), ('val', args.val_count)]:
            for cls in classes:
                selected = sorted([m for m in members if Path(m.name).parts[1:3] == (split, cls)], key=lambda m: m.name)[:limit]
                for index, member in enumerate(selected):
                    data = archive.extractfile(member).read()
                    out = args.out / split / cls / f'{index:04d}.png'
                    out.parent.mkdir(parents=True, exist_ok=True)
                    Image.open(io.BytesIO(data)).convert('RGB').save(out)
                    records.append(dict(source=member.name, source_sha256=hashlib.sha256(data).hexdigest(), path=str(out.relative_to(args.out)), png_sha256=digest(out)))
    manifest = dict(pillow_version=pillow_version, source_url=URL, source_description='https://github.com/fastai/imagenette', archive_sha256=digest(args.archive), canonicalization='Pillow RGB conversion only; original spatial dimensions preserved', classes=classes, records=records)
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(root=str(args.out), classes=classes, images=len(records)), indent=2))


def runtime(args):
    actual = subprocess.check_output(['git', '-C', str(args.upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != PIN:
        raise SystemExit(f'Expected {PIN}, got {actual}')
    sys.path.insert(0, str(args.upstream.resolve()))
    import torch
    torch.set_num_threads(args.threads)
    if getattr(args, 'amp', False) and not args.device.startswith('cuda'):
        raise SystemExit('--amp requires a CUDA device')
    torch.set_float32_matmul_precision('high' if args.tf32 else 'highest')
    torch.backends.cudnn.allow_tf32 = args.tf32
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable; no silent CPU fallback')
    return torch


def extractor(args, torch):
    import torchvision.models as tvm
    from src.extractors.image.resnet_extractor import ResNetFeatureExtractor
    model = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1).eval()
    model.requires_grad_(False)
    return ResNetFeatureExtractor(model, mode=args.feature_mode, standardize=args.standardize).to(args.device)


def load_bank(root, cls, res, crop_res, torch):
    from src.datasets import ClassFolder
    from src.augmentation import build_aug
    ds = ClassFolder(str(root), cls, res=res)
    if len(ds) == 0:
        raise ValueError(f'Empty class {cls} in {root}')
    return build_aug('none', crop_res)(torch.stack([ds[i][0] for i in range(len(ds))]))


def evaluate_bank(args, torch, encoder, bank, bank_classes=None):
    from src.evaluation.coverage import per_class_coverage
    from src.evaluation.knn import knn_accuracy
    from src.augmentation import build_aug
    if encoder.mode != 'cls':
        from src.extractors.image.resnet_extractor import ResNetFeatureExtractor
        encoder = ResNetFeatureExtractor(encoder.backbone, mode='cls', standardize=encoder.standardize)
    classes = bank_classes or [args.class_index]
    banks = bank if isinstance(bank, list) else [bank]
    with torch.no_grad():
        queries, supports, qlabels, labels = [], [], [], []
        for cls, images in zip(classes, banks):
            val = load_bank(args.val_dir, cls, args.res, args.crop_res, torch).to(args.device)
            query = encoder(val)['cls'].float()
            images = build_aug('none', args.crop_res)(images.to(args.device))
            support = encoder(images)['cls'].float()
            queries.append(query); supports.append(support)
            labels.append(torch.full((len(support),), cls, dtype=torch.long, device=args.device))
            qlabels.append(torch.full((len(query),), cls, dtype=torch.long, device=args.device))
        query, support = torch.cat(queries), torch.cat(supports)
        labels, qlabels = torch.cat(labels), torch.cat(qlabels)
        coverage = per_class_coverage(support, labels, query, qlabels, args.coverage_k)
        return dict(evaluation_feature_mode='cls', coverage={str(k): v if math.isfinite(v) else None for k, v in coverage.items()}, knn_accuracy_percent=knn_accuracy(query, qlabels, support, labels), note='Single-class kNN is trivially 100%; coverage and kNN are feature-space diagnostics, not trained-classifier quality benchmarks.' if len(classes)==1 else 'Held-out feature-space kNN and coverage diagnostics only; no trained evaluation classifier and no convergence claim.')


def run(args):
    process_start = time.perf_counter()
    torch = runtime(args)
    import numpy as np
    import torchvision
    import PIL
    from src.augmentation import build_aug
    from src.pyramid import ImagePyramid, PixelParameterization
    from src.distillation.drifting import drifting_loss, single_feature_loss
    def sync():
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
    def autocast():
        return torch.autocast('cuda', dtype=torch.float16) if args.amp else nullcontext()
    encoder = extractor(args, torch)
    if args.operation == 'evaluate':
        banks = []
        for path in args.synthetic:
            if path.suffix == '.safetensors':
                from safetensors.torch import load_file
                tensors = load_file(str(path))
                if len(tensors) != 1:
                    raise ValueError(f'Expected one image bank in {path}, found {list(tensors)}')
                banks.append(next(iter(tensors.values())))
            else:
                banks.append(torch.from_numpy(np.load(path, allow_pickle=False)))
        classes = args.class_indices or [args.class_index]
        if len(classes) != len(banks):
            raise ValueError('--class-indices must match number of --synthetic paths')
        result = evaluate_bank(args, torch, encoder, banks, classes)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2)); return
    eager_encoder = encoder
    if args.mode == 'compiled':
        encoder = torch.compile(encoder)
    kernel = torch.compile(single_feature_loss) if args.mode == 'compiled' else single_feature_loss
    loss_fn = functools.partial(kernel, temps=tuple(args.temps))
    real = load_bank(args.data_dir, args.class_index, args.res, args.crop_res, torch)
    sync(); feature_start = time.perf_counter()
    parts = {}
    with torch.no_grad():
        for start in range(0, len(real), args.pos_batch):
            with autocast():
                features = encoder(real[start:start+args.pos_batch].to(args.device))
            for key, value in features.items():
                parts.setdefault(key, []).append(value)
    pos = {k: torch.cat(v) for k, v in parts.items()}
    sync(); feature_seconds = time.perf_counter()-feature_start
    # Upstream seeds immediately before class work; feature extraction consumes no RNG.
    torch.manual_seed(args.seed)
    common = dict(num_images=args.num_images, syn_res=args.syn_res, lr=args.lr, device=args.device)
    syn = (PixelParameterization(**common, init_std=(int(math.log2(args.start_res))+1)**-.5)
           if args.parameterization == 'pixel' else ImagePyramid(**common, start_res=args.start_res))
    aug = build_aug(args.aug_syn, args.crop_res, noise_std=args.noise_std, scale=(args.min_crop,args.max_crop), ratio=(args.min_ratio,args.max_ratio))
    # Match the explicit fp32 Rust baseline: no scaling without AMP. Upstream
    # optimize_image always constructs GradScaler on CUDA; this precision-only
    # harness setting is recorded and does not change the drifting algorithm.
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and args.device.startswith('cuda'))
    sync(); setup_seconds = time.perf_counter()-process_start
    if args.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for step in range(args.steps):
        sync(); start = time.perf_counter()
        x = aug(syn.get_data().repeat(args.augs_per_batch, 1, 1, 1))
        with autocast():
            loss, _, _, _ = drifting_loss(x, encoder, pos, loss_fn)
        syn.optimizer.zero_grad()
        scaler.scale(loss).backward(); scaler.step(syn.optimizer); scaler.update()
        if args.parameterization == 'pyramid' and (step+1) % args.extend_every == 0:
            syn.extend_pyramid()
        sync(); times.append(time.perf_counter()-start); losses.append(loss.item())
        print(f'{args.mode} {step+1}/{args.steps} {times[-1]:.6f}s loss={losses[-1]:.8g}', flush=True)
    training_memory = dict(cpu_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if args.device.startswith('cuda'):
        training_memory.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(), cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    bank = syn.get_data().detach()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.with_suffix('.synthetic.npy'), bank.cpu().numpy(), allow_pickle=False)
    quality = evaluate_bank(args, torch, eager_encoder, bank) if args.val_dir else None
    steady = times[args.warmup:]
    result = dict(upstream_commit=PIN, implementation='unchanged upstream components; explicit timing harness mirrors optimize_image loop', mode=args.mode, amp=args.amp, grad_scaler_enabled=args.amp and args.device.startswith('cuda'), torch=torch.__version__, torchvision=torchvision.__version__, pillow=PIL.__version__, numpy=np.__version__, python=sys.version, platform=platform.platform(), harness_sha256=digest(Path(__file__)), device=args.device, device_name=torch.cuda.get_device_name() if args.device.startswith('cuda') else 'cpu', threads=args.threads, precision=dict(matmul_precision=torch.get_float32_matmul_precision(), matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32), encoder_weight_sha256=digest(Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'), feature_dtypes={k:str(v.dtype) for k,v in pos.items()}, loss_dtype=str(loss.dtype), settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, setup_seconds=setup_seconds, feature_precompute_seconds=feature_seconds, first_step_seconds=times[0], warmup_steps=args.warmup, steady_median_seconds=statistics.median(steady), steady_mean_seconds=statistics.mean(steady), step_seconds=times, losses=losses, memory=training_memory, quality=quality, data_manifest_sha256=digest(args.data_dir.parent/'manifest.json') if (args.data_dir.parent/'manifest.json').exists() else None, timing_note='GPU synchronized per step; setup includes first compiled real-feature invocation; first synthetic step includes compilation/backward cold costs. Compile disk cache state is not forcibly cleared.')
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('setup_seconds','first_step_seconds','steady_median_seconds','memory','quality')}, indent=2))


def compare(args):
    """Summarize already-measured runs without consuming GPU time."""
    import numpy as np
    from safetensors.numpy import load_file
    rows, images, upstream_images = [], [], []
    for precision in ('fp32', 'amp'):
        native_path = args.rust_dir / precision / 'run.json'
        if not native_path.exists():
            continue
        native = json.loads(native_path.read_text())
        if native['upstream_commit'] != PIN:
            raise ValueError('Rust benchmark upstream revision differs')
        for cls in native['classes']:
            index = cls['class_index']
            identity = json.loads((args.rust_dir / precision / f'{index:04d}/done.json').read_text())['identity']
            tensors = load_file(args.rust_dir / precision / f'{index:04d}/images.safetensors')
            if len(tensors) != 1:
                raise ValueError('Expected one native image bank')
            bank = next(iter(tensors.values()))
            eager_bank = np.load(args.reference_dir / f'eager-{precision}-class{index}.synthetic.npy', allow_pickle=False).astype(np.float64)
            compiled_bank = np.load(args.reference_dir / f'compiled-{precision}-class{index}.synthetic.npy', allow_pickle=False).astype(np.float64)
            upstream_difference = eager_bank - compiled_bank
            upstream_images.append(dict(precision=precision, class_index=index, rmse=float(np.sqrt(np.square(upstream_difference).mean())), max_abs=float(np.abs(upstream_difference).max())))
            warm = cls['benchmark_warmup_steps']
            rust_median = statistics.median(cls['step_seconds'][warm:])
            for mode in ('eager', 'compiled'):
                path = args.reference_dir / f'{mode}-{precision}-class{index}.json'
                reference = json.loads(path.read_text())
                matched = []
                if cls['completed_steps'] != reference['settings']['steps'] or warm != reference['warmup_steps']:
                    raise ValueError('Step counts or excluded warmup differ')
                if 'actual_cpu_threads' in native and native['actual_cpu_threads'] != reference['threads']:
                    raise ValueError('CPU thread counts differ')
                for key in ('lr','num_images','augs_per_batch','res','crop_res','syn_res','start_res','parameterization','aug_syn','noise_std','min_crop','max_crop','min_ratio','max_ratio','temps','amp','tf32'):
                    if identity['options'][key] != reference['settings'][key]:
                        raise ValueError(f'{precision}/{index}: mismatched {key}')
                    matched.append(key)
                if reference['upstream_commit'] != PIN or native['encoder']['mode'] != reference['settings']['feature_mode'] or native['encoder']['standardize'] != reference['settings']['standardize']:
                    raise ValueError('Feature encoder configuration differs')
                target = np.load(path.with_suffix('.synthetic.npy'), allow_pickle=False)
                if target.shape != bank.shape:
                    raise ValueError('Synthetic bank shapes differ')
                difference = bank.astype(np.float64) - target.astype(np.float64)
                images.append(dict(precision=precision, class_index=index, upstream_mode=mode, rmse=float(np.sqrt(np.square(difference).mean())), max_abs=float(np.abs(difference).max())))
                rows.append(dict(precision=precision, class_index=index, upstream_mode=mode, rust_steady_median_seconds=rust_median, upstream_steady_median_seconds=reference['steady_median_seconds'], rust_over_upstream_time_ratio=rust_median/reference['steady_median_seconds'], rust_first_step_seconds=cls['step_seconds'][0], upstream_first_step_seconds=reference['first_step_seconds'], upstream_setup_seconds=reference['setup_seconds'], rust_feature_precompute_seconds=cls['feature_precompute_seconds'], upstream_feature_precompute_seconds=reference['feature_precompute_seconds'], rust_memory=cls['peak_cuda_memory'], rust_feature_precompute_memory=cls.get('feature_precompute_peak_cuda_memory'), rust_cpu_peak_rss_kib=native.get('cpu_peak_rss_kib'), upstream_memory=reference['memory'], matched_options=matched))
    repeats = {}
    for mode in ('eager', 'compiled', 'rust'):
        medians = []
        for repetition in (1,2,3):
            if mode == 'rust':
                name = 'fp32' if repetition==1 else f'fp32-repeat{repetition}'
                path = args.rust_dir / name / 'run.json'
                if not path.exists(): continue
                report = json.loads(path.read_text())['classes'][0]
                median = statistics.median(report['step_seconds'][report['benchmark_warmup_steps']:])
            else:
                suffix = '' if repetition==1 else f'-repeat{repetition}'
                path = args.reference_dir / f'{mode}-fp32-class0{suffix}.json'
                if not path.exists(): continue
                median = json.loads(path.read_text())['steady_median_seconds']
            medians.append(median)
        repeats[mode] = dict(run_medians_seconds=medians, median_of_run_medians_seconds=statistics.median(medians), min_run_median_seconds=min(medians), max_run_median_seconds=max(medians))
    controlled = []
    controlled_upstream_images = None
    path = args.rust_dir / 'controlled-fp32/run.json'
    if path.exists():
        eager_bank = np.load(args.reference_dir / 'controlled-eager-fp32.synthetic.npy', allow_pickle=False).astype(np.float64)
        compiled_bank = np.load(args.reference_dir / 'controlled-compiled-fp32.synthetic.npy', allow_pickle=False).astype(np.float64)
        upstream_delta = eager_bank - compiled_bank
        controlled_upstream_images = dict(rmse=float(np.sqrt(np.square(upstream_delta).mean())), max_abs=float(np.abs(upstream_delta).max()))
        native = json.loads(path.read_text())
        cls = native['classes'][0]
        warm = cls['benchmark_warmup_steps']
        native_values = np.array(cls['step_seconds'][warm:])
        tensors = load_file(path.parent / '0000/images.safetensors')
        bank = next(iter(tensors.values())).astype(np.float64)
        for mode in ('eager', 'compiled'):
            ref_path = args.reference_dir / f'controlled-{mode}-fp32.json'
            reference = json.loads(ref_path.read_text())
            if native['upstream_commit'] != reference['upstream_commit'] or native['actual_cpu_threads'] != reference['threads'] or cls['completed_steps'] != reference['settings']['steps'] or warm != reference['warmup_steps']:
                raise ValueError('Controlled run revision/threads/steps/warmup differ')
            for key in ('lr','num_images','augs_per_batch','res','crop_res','syn_res','start_res','parameterization','aug_syn','noise_std','min_crop','max_crop','min_ratio','max_ratio','temps','amp','tf32'):
                if native['arguments'][key] != reference['settings'][key]:
                    raise ValueError(f'Controlled run differs on {key}')
            target = np.load(ref_path.with_suffix('.synthetic.npy'), allow_pickle=False).astype(np.float64)
            delta = bank - target
            controlled.append(dict(upstream_mode=mode, threads=native['actual_cpu_threads'], steps=cls['completed_steps'], warmup=warm, rust_median_seconds=float(np.median(native_values)), rust_p10_seconds=float(np.quantile(native_values,.1)), rust_p90_seconds=float(np.quantile(native_values,.9)), upstream_median_seconds=reference['steady_median_seconds'], rust_over_upstream_time_ratio=float(np.median(native_values))/reference['steady_median_seconds'], image_rmse=float(np.sqrt(np.square(delta).mean())), image_max_abs=float(np.abs(delta).max()), rust_optimization_memory=cls['peak_cuda_memory'], rust_feature_precompute_memory=cls.get('feature_precompute_peak_cuda_memory'), upstream_optimization_memory=reference['memory']))
    quality = {path.stem: json.loads(path.read_text()) for path in sorted(args.reference_dir.glob('quality-*.json'))}
    summary = dict(upstream_commit=PIN, methodology='Exploratory 30-step real Imagenette subset; synchronized CUDA step timing excludes first 5 steps. Repeated FP32 class0 run medians show observed variability; optional controlled FP32 uses 200 steps/20 warmup and one CPU thread. No universal performance or convergence claim.', rows=rows, controlled_fp32=controlled, controlled_upstream_eager_vs_compiled_images=controlled_upstream_images, fp32_class0_repeats=repeats, image_comparisons=images, upstream_eager_vs_compiled_images=upstream_images, heldout_quality=quality, dataset_manifest_sha256=digest(Path(reference['settings']['data_dir']).parent/'manifest.json') if (Path(reference['settings']['data_dir']).parent/'manifest.json').exists() else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(f'Wrote {args.out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    p = sub.add_parser('compare')
    p.add_argument('--reference-dir', type=Path, required=True)
    p.add_argument('--rust-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--archive', type=Path, default=Path('/tmp/blockflow-imagenette2-160.tgz'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--classes', type=int, default=2)
    p.add_argument('--train-count', type=int, default=20)
    p.add_argument('--val-count', type=int, default=20)
    for operation in ('run','evaluate'):
        p = sub.add_parser(operation)
        p.add_argument('--upstream', type=Path, required=True)
        p.add_argument('--out', type=Path, required=True)
        p.add_argument('--val-dir', type=Path, required=operation=='evaluate')
        p.add_argument('--class-index', type=int, default=0)
        p.add_argument('--res', type=int, default=256)
        p.add_argument('--crop-res', type=int, default=224)
        p.add_argument('--device', default='cuda:0')
        p.add_argument('--threads', type=int, default=8)
        p.add_argument('--tf32', action='store_true', help='Match upstream main: high matmul precision and cuDNN TF32')
        p.add_argument('--feature-mode', choices=['cls','cls_grid2'], default='cls')
        p.add_argument('--standardize', action='store_true')
        p.add_argument('--coverage-k', type=int, default=5)
        if operation=='evaluate':
            p.add_argument('--synthetic', type=Path, nargs='+', required=True)
            p.add_argument('--class-indices', type=int, nargs='+')
            continue
        p.add_argument('--data-dir', type=Path, required=True)
        p.add_argument('--mode', choices=['eager','compiled'], default='eager')
        p.add_argument('--amp', action='store_true')
        p.add_argument('--steps', type=int, default=30)
        p.add_argument('--warmup', type=int, default=5)
        p.add_argument('--seed', type=int, default=0)
        p.add_argument('--num-images', type=int, default=2)
        p.add_argument('--syn-res', type=int, default=256)
        p.add_argument('--start-res', type=int, default=8)
        p.add_argument('--parameterization', choices=['pyramid','pixel'], default='pyramid')
        p.add_argument('--lr', type=float, default=.01)
        p.add_argument('--extend-every', type=int, default=200)
        p.add_argument('--augs-per-batch', type=int, default=2)
        p.add_argument('--pos-batch', type=int, default=20)
        p.add_argument('--temps', type=float, nargs='+', default=[.5])
        p.add_argument('--aug-syn', choices=['standard','none','resize'], default='standard')
        p.add_argument('--noise-std', type=float, default=.1)
        p.add_argument('--min-crop', type=float, default=.08)
        p.add_argument('--max-crop', type=float, default=1.)
        p.add_argument('--min-ratio', type=float, default=.75)
        p.add_argument('--max-ratio', type=float, default=4/3)
    args = parser.parse_args()
    if args.operation == 'prepare': prepare(args)
    elif args.operation == 'compare': compare(args)
    else:
        if args.operation=='run' and not 0 <= args.warmup < args.steps:
            parser.error('Require 0 <= warmup < steps')
        run(args)

if __name__=='__main__':
    main()
