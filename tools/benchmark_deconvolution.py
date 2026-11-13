#!/usr/bin/env python3
"""Compare independent Blockflow and external deconwolf-rs release solvers.

Requires NumPy for fixture generation/quality checks only. A temporary external
reference executable calls the upstream library's public API; it is not linked
into Blockflow and adds no dependency to Blockflow's manifests. The reference
checkout is supplied explicitly, and its exact revision is recorded.
"""
import argparse
import json
import os
import platform
from pathlib import Path
import statistics
import sys
import subprocess
import tempfile

import numpy as np

REFERENCE = r'''
use std::{fs,io::Write,time::Instant};
use deconwolf::{core::FimImage,deconv::{config::{DwOpts,IterType,StartCondition},method::DeconvMethod,rl::RlMethod,shb::ShbMethod},fft::{FftContext,rustfft_backend::RustFftBackend}};
fn read(path:&str)->Vec<f32>{fs::read(path).unwrap().chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect()}
fn main(){
 let args:Vec<_>=std::env::args().collect();
 let shape:Vec<usize>=args[3].split(',').map(|v|v.parse().unwrap()).collect();
 let p:Vec<usize>=args[4].split(',').map(|v|v.parse().unwrap()).collect();
 let n:usize=args[5].parse().unwrap();
 let image=FimImage::from_vec(shape[2],shape[1],shape[0],read(&args[1])).unwrap();
 let mut psf=FimImage::from_vec(p[2],p[1],p[0],read(&args[2])).unwrap(); psf.normalize_sum1();
 let options=DwOpts{iter_type:IterType::Fixed,n_iter:n,start_condition:StartCondition::Flat,bg:0.01,offset:0.,border_quality:2,verbosity:0,..Default::default()};
 let start=Instant::now();
 let fft=FftContext::<RustFftBackend>::new(shape[2]+p[2]-1,shape[1]+p[1]-1,shape[0]+p[0]-1,1).unwrap();
 let output=if args[6]=="rl"{RlMethod.deconvolve(&image,&psf,&options,&fft).unwrap()}else{ShbMethod.deconvolve(&image,&psf,&options,&fft).unwrap()};
 let seconds=start.elapsed().as_secs_f64();
 let mut file=fs::File::create(&args[7]).unwrap();
 for v in output.as_slice(){file.write_all(&v.to_le_bytes()).unwrap();}
 println!("{{\"seconds\":{seconds}}}");
}
'''


def run(command, **kwargs):
    result = subprocess.run(command, check=False, text=True, **kwargs)
    if result.returncode and kwargs.get("capture_output"):
        print(result.stdout, file=sys.stderr)
        print(result.stderr, file=sys.stderr)
    result.check_returncode()
    return result


def triple(text):
    values = tuple(map(int, text.split(',')))
    if len(values) != 3 or min(values) < 1:
        raise argparse.ArgumentTypeError('expected three positive z,y,x integers')
    return values


def fixture(shape, psf_shape, out):
    radius = np.array(psf_shape) // 2
    latent = np.array(shape) + 2 * radius
    z, y, x = np.ogrid[tuple(slice(-int(r), int(n + r)) for n, r in zip(shape, radius))]
    truth = np.full(tuple(latent), 4., dtype=np.float64)
    for point, widths, amplitude in [((.3, .35, .4), (1.7, 2.2, 2.8), 220.),
                                      ((.6, .65, .7), (2.7, 1.5, 2.), 150.),
                                      ((.8, .2, .6), (1.2, 3., 1.7), 190.)]:
        truth += amplitude * np.exp(-.5 * sum(((a - f * n) / w)**2
                      for a, f, n, w in zip((z,y,x), point, shape, widths)))
    kz, ky, kx = np.ogrid[tuple(slice(-int(r), int(r+1)) for r in radius)]
    # Finite, nonseparable PSF with an asymmetric weak side lobe.
    psf = np.exp(-.5 * (kz*kz/1.4 + ky*ky/2.1 + kx*kx/2.8 + .18*kz*kx))
    psf += .12 * np.exp(-.5*((kz-.5)**2/1.1 + (ky+.4)**2/1.6 + (kx-1.)**2/1.3))
    psf = psf.astype(np.float32)
    normalized = psf.astype(np.float64) / psf.astype(np.float64).sum()
    extent = tuple(latent + np.array(psf_shape) - 1)
    padded = np.zeros(extent)
    padded[tuple(slice(int(n)) for n in latent)] = truth
    kernel = np.zeros(extent)
    for index in np.ndindex(psf_shape):
        offset = tuple(int((k-r) % n) for k,r,n in zip(index,radius,extent))
        kernel[offset] = normalized[index]
    blurred = np.fft.irfftn(np.fft.rfftn(padded)*np.fft.rfftn(kernel), s=extent, axes=(0,1,2))
    crop = tuple(slice(int(r),int(r+n)) for r,n in zip(radius,shape))
    data = np.random.default_rng(1743).poisson(np.maximum(blurred[crop],0.)).astype('<f4')
    expected = truth[crop].astype('<f4')
    data.tofile(out/'input.f32')
    psf.astype('<f4').tofile(out/'psf.f32')
    expected.tofile(out/'truth.f32')
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deconwolf', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--shape', type=triple, default=(32,64,96))
    parser.add_argument('--psf-shape', type=triple, default=(5,7,9))
    parser.add_argument('--iterations', type=int, default=12)
    parser.add_argument('--method', choices=['rl','shb'], default='shb')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--reference-target', type=Path, help='Reusable external Cargo target directory')
    args = parser.parse_args()
    if args.iterations < 2 or args.repeats < 1 or any(d%2 == 0 for d in args.psf_shape):
        parser.error('need iterations>=2, repeats>=1, and odd PSF dimensions')
    repo = Path(__file__).resolve().parents[1]
    upstream = args.deconwolf.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out.resolve()
    expected = fixture(args.shape,args.psf_shape,out)
    env = dict(os.environ, RAYON_NUM_THREADS='1')
    run(['cargo','build','--release','-p','blockflow-deconvolution-ome-zarr','--bin','deconvolution_bench'], cwd=repo, env=env)
    with tempfile.TemporaryDirectory(prefix='blockflow-deconvolution-reference-') as temp:
        project=Path(temp)
        (project/'src').mkdir()
        (project/'Cargo.toml').write_text('[workspace]\n[package]\nname="deconvolution-reference"\nversion="0.0.0"\nedition="2021"\n[dependencies]\ndeconwolf={path='+json.dumps(str(upstream))+'}\n')
        (project/'src/main.rs').write_text(REFERENCE)
        reference_target = (args.reference_target or out.parent/'blockflow-deconvolution-reference-target').resolve()
        reference_env = dict(env, CARGO_TARGET_DIR=str(reference_target))
        run(['cargo','build','--release','--manifest-path',str(project/'Cargo.toml')], env=reference_env)
        own=repo/'target/release/deconvolution_bench'
        reference=reference_target/'release/deconvolution-reference'
        records=[]
        shape=','.join(map(str,args.shape)); psf_shape=','.join(map(str,args.psf_shape))
        for count in [1,args.iterations]:
            # Alternate process order. File I/O lies outside reported solve times.
            for repeat in range(args.repeats):
                for implementation in (['blockflow','deconwolf-rs'] if repeat%2==0 else ['deconwolf-rs','blockflow']):
                    output=out/f'{implementation}-{count}-{repeat}.f32'
                    if implementation=='blockflow':
                        command=[str(own),'--shape',shape,'--psf-shape',psf_shape,'--input-raw',str(out/'input.f32'),'--psf-raw',str(out/'psf.f32'),'--output-raw',str(output),'--iterations',str(count),'--method',args.method]
                    else:
                        command=[str(reference),str(out/'input.f32'),str(out/'psf.f32'),shape,psf_shape,str(count),args.method,str(output)]
                    rss=out/f'{implementation}-{count}-{repeat}.rss'
                    result=run(['/usr/bin/time','-f','%M','-o',str(rss),*command], env=env, capture_output=True)
                    metadata=json.loads(result.stdout.strip().splitlines()[-1])
                    restored=np.fromfile(output,dtype='<f4').reshape(args.shape)
                    metadata.update(implementation=implementation,iterations=count,repeat=repeat,peak_rss_kib=int(rss.read_text().strip()),mse_to_truth=float(np.mean((restored.astype(np.float64)-expected)**2)))
                    records.append(metadata)
                    print(json.dumps(metadata),flush=True)
        def median(implementation,count,key):
            return statistics.median(r[key] for r in records if r['implementation']==implementation and r['iterations']==count)
        a=np.fromfile(out/f'blockflow-{args.iterations}-0.f32',dtype='<f4')
        b=np.fromfile(out/f'deconwolf-rs-{args.iterations}-0.f32',dtype='<f4')
        delta=a.astype(np.float64)-b
        own_time=median('blockflow',args.iterations,'seconds'); ref_time=median('deconwolf-rs',args.iterations,'seconds')
        rmse=float(np.sqrt(np.mean(delta**2)))
        quality_ratio=median('blockflow',args.iterations,'mse_to_truth')/median('deconwolf-rs',args.iterations,'mse_to_truth')
        summary={'shape':args.shape,'psf_shape':args.psf_shape,'iterations':args.iterations,'method':args.method,'repeats':args.repeats,'threads':1,
            'host_platform':platform.platform(),
            'cpu_model':next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')), 'unknown'),
            'rustc_version':run(['rustc','--version'],capture_output=True).stdout.strip(),
            'reference_revision':run(['git','-C',str(upstream),'rev-parse','HEAD'],capture_output=True).stdout.strip(),
            'blockflow_seconds':own_time,'reference_seconds':ref_time,'speedup_reference_over_blockflow':ref_time/own_time,
            'blockflow_incremental_seconds_per_iteration':(own_time-median('blockflow',1,'seconds'))/(args.iterations-1),
            'reference_incremental_seconds_per_iteration':(ref_time-median('deconwolf-rs',1,'seconds'))/(args.iterations-1),
            'blockflow_peak_rss_kib':median('blockflow',args.iterations,'peak_rss_kib'),'reference_peak_rss_kib':median('deconwolf-rs',args.iterations,'peak_rss_kib'),
            'output_rmse':rmse,'output_max_absolute_difference':float(np.max(np.abs(delta))),
            'mse_to_truth_ratio_blockflow_over_reference':quality_ratio,
            'equivalent_quality_within_one_percent':bool(abs(quality_ratio-1.)<=.01),
            'speed_target_met':bool(own_time<=ref_time and abs(quality_ratio-1.)<=.01),
            'timing_scope':'In-memory solve including setup and initialization; fixture reads and result writes excluded. Incremental iteration slope subtracts separately measured 1-iteration median. Equivalent-quality timing uses matched iterations only when truth-MSE agrees within 1%.',
            'records':records}
        (out/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2))
        if not summary['speed_target_met']:
            raise SystemExit('Speed/quality target not met; see results.json')

if __name__=='__main__':
    main()
