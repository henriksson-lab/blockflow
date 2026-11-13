#!/usr/bin/env python3
"""Compare Blockflow with unmodified original Deconwolf C solver objects.

CPU-only: native optimized Release, FFTW_MEASURE and warmed, isolated FFTW
wisdom. Includes setup in solve time; excludes fixture and result file I/O.
Reports iteration curves and fastest sampled time to a symmetric common
phantom-MSE target, without assuming matching iteration conventions.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import statistics
import subprocess
import time

import numpy as np
from benchmark_deconvolution import fixture, triple, run

HARNESS = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include "dw.h"
#include "fim.h"
#include "method_rl.h"
#include "method_shb.h"
static const char *wisdom;
/* Redirect only filesystem cache operations; original solver/FFT code is
   linked unchanged. Do not create directories in the user's HOME. */
int __wrap_dw_ensuredir(const char *path) { (void)path; return -1; }
int __real_fftwf_import_wisdom_from_filename(const char *);
int __real_fftwf_export_wisdom_to_filename(const char *);
int __wrap_fftwf_import_wisdom_from_filename(const char *p) { (void)p; return __real_fftwf_import_wisdom_from_filename(wisdom); }
int __wrap_fftwf_export_wisdom_to_filename(const char *p) { (void)p; return __real_fftwf_export_wisdom_to_filename(wisdom); }
static float *read_data(const char *path,size_t n) {
 FILE *f=fopen(path,"rb"); if(!f){perror(path);exit(2);}
 float *a=fim_malloc(n*sizeof(float)); if(fread(a,sizeof(float),n,f)!=n){fprintf(stderr,"short input\n");exit(2);} fclose(f);return a;
}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char **argv) {
 if(argc!=10)return 2;
 int z,y,x,pz,py,px; if(sscanf(argv[3],"%d,%d,%d",&z,&y,&x)!=3||sscanf(argv[4],"%d,%d,%d",&pz,&py,&px)!=3)return 2;
 int iterations=atoi(argv[5]),threads=atoi(argv[7]); wisdom=argv[9];
 float *image=read_data(argv[1],(size_t)z*y*x),*psf=read_data(argv[2],(size_t)pz*py*px);
 fim_normalize_sum1(psf,px,py,pz);
 dw_opts *opts=dw_opts_new();
 opts->nThreads_FFT=threads;opts->nThreads_OMP=threads;opts->verbosity=0;opts->color=0;
 opts->nIter=iterations;opts->iter_type=DW_ITER_FIXED;opts->start_condition=DW_START_FLAT;
 opts->bg_auto=0;opts->bg=0.01f;opts->offset=0;opts->borderQuality=2;
 opts->fftw3_planning=FFTW_MEASURE;opts->log=fopen("/dev/null","w");
 omp_set_num_threads(threads);omp_set_dynamic(0);omp_set_schedule(omp_sched_static,0);
 double started=now();
 float *output=strcmp(argv[6],"rl")==0 ? deconvolve_rl(image,x,y,z,psf,px,py,pz,opts) : deconvolve_shb(image,x,y,z,psf,px,py,pz,opts);
 double seconds=now()-started;
 FILE *f=fopen(argv[8],"wb");if(!f)return 2;fwrite(output,sizeof(float),(size_t)z*y*x,f);fclose(f);
 printf("{\"seconds\":%.9f,\"iterations\":%d,\"threads\":%d}\n",seconds,iterations,threads);
 fim_free(image);fim_free(output);return 0;
}
'''


def build_reference(source, build, out):
    run(['cmake','-S',str(source),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release',
         '-DENABLE_GPU=OFF','-DENABLE_NATIVE_OPTIMIZATION=ON'])
    run(['cmake','--build',str(build),'--target','dw','-j','2'])
    harness=out/'reference.c'
    harness.write_text(HARNESS)
    obj=out/'reference.o'
    run(['cc','-O3','-DNDEBUG','-march=native','-mtune=native','-flto','-fopenmp',
         '-I',str(source/'src'),'-I',str(source/'src/kdtree/include'),
         '-I',str(source/'src/trafo/src'),'-c',str(harness),'-o',str(obj)])
    tokens=shlex.split((build/'CMakeFiles/dw.dir/link.txt').read_text())
    tokens=[str(obj) if t.endswith('/deconwolf_cli.c.o') else t for t in tokens]
    binary=out/'original-deconwolf-reference'
    tokens[tokens.index('-o')+1]=str(binary)
    tokens += ['-Wl,--wrap=dw_ensuredir','-Wl,--wrap=fftwf_import_wisdom_from_filename',
               '-Wl,--wrap=fftwf_export_wisdom_to_filename']
    run(tokens,cwd=build)
    return binary, tokens


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',required=True,type=Path)
    p.add_argument('--build',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--shape',type=triple,default=(56,90,120))
    p.add_argument('--psf-shape',type=triple,default=(5,7,9))
    p.add_argument('--method',choices=['rl','shb'],default='shb')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--counts',default='1,2,3,4,5,8,12,16,20,24')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--quality-slack',type=float,default=.01)
    args=p.parse_args()
    if args.threads<1 or args.repeats<1 or not 0<=args.quality_slack<=.1:
        p.error('positive threads/repeats and quality slack between 0 and .1 required')
    counts=sorted(set(map(int,args.counts.split(','))))
    if min(counts)<1:p.error('positive iteration counts required')
    repo=Path(__file__).resolve().parents[1]
    source=args.original.resolve();build=args.build.resolve()
    args.out.mkdir(parents=True,exist_ok=False);out=args.out.resolve()
    truth=fixture(args.shape,args.psf_shape,out)
    psf=np.fromfile(out/'psf.f32',dtype='<f4').reshape(args.psf_shape)
    assert np.unravel_index(psf.argmax(),psf.shape)==tuple(d//2 for d in psf.shape),'PSF maximum must coincide with declared center'
    run(['cargo','build','--release','-p','blockflow-deconvolution-ome-zarr','--bin','deconvolution_bench'],cwd=repo)
    original,link=build_reference(source,build,out)
    own=repo/'target/release/deconvolution_bench'
    shape=','.join(map(str,args.shape));pshape=','.join(map(str,args.psf_shape))
    env=dict(os.environ,RAYON_NUM_THREADS=str(args.threads),OMP_NUM_THREADS=str(args.threads),OMP_DYNAMIC='FALSE')
    wisdom=out/'fftw-wisdom.dat'
    modes=['blockflow-whole','deconwolf-c']
    if args.threads>1:modes.insert(1,'blockflow-tiled')
    def invocation(mode,n,path):
        if mode=='deconwolf-c':
            return [str(original),str(out/'input.f32'),str(out/'psf.f32'),shape,pshape,str(n),args.method,str(args.threads),str(path),str(wisdom)]
        cmd=[str(own),'--shape',shape,'--psf-shape',pshape,'--input-raw',str(out/'input.f32'),
             '--psf-raw',str(out/'psf.f32'),'--output-raw',str(path),'--iterations',str(n),
             '--method',args.method,'--workers',str(args.threads),'--sensitivity-threshold','0.01']
        if mode=='blockflow-tiled':
            block=tuple(max(1,(s+d-1)//2) for s,d in zip(args.shape,args.psf_shape))
            cmd += ['--block',','.join(map(str,block))]
        return cmd
    # Untimed priming, recorded separately. FFTW_MEASURE is allowed to do its
    # full native planning and retain wisdom; it is not forced into ESTIMATE.
    warm=[]
    for mode in modes:
        output=out/f'{mode}-warm.f32'
        started=time.perf_counter()
        r=run(invocation(mode,1,output),cwd=out,env=env,capture_output=True)
        metadata=json.loads(r.stdout.strip().splitlines()[-1])
        metadata.update(mode=mode,process_seconds=time.perf_counter()-started)
        warm.append(metadata)
        print('warmup',json.dumps(metadata),flush=True)
    assert wisdom.exists(),'isolated FFTW wisdom was not created'
    records=[]
    # Counts have identical input/PSF. Original C numerical conventions are
    # preserved, including its flat guess and iteration behavior.
    for n in counts:
        for repeat in range(args.repeats):
            order=modes if repeat%2==0 else list(reversed(modes))
            for mode in order:
                output=out/f'{mode}-{n}-{repeat}.f32';rss=output.with_suffix('.rss')
                r=run(['/usr/bin/time','-f','%M','-o',str(rss),*invocation(mode,n,output)],
                      cwd=out,env=env,capture_output=True)
                d=json.loads(r.stdout.strip().splitlines()[-1])
                restored=np.fromfile(output,dtype='<f4').reshape(args.shape)
                assert np.isfinite(restored).all(),mode
                d.update(mode=mode,iterations=n,repeat=repeat,peak_rss_kib=int(rss.read_text().strip()),
                         mse_to_truth=float(np.mean((restored.astype(np.float64)-truth)**2)))
                records.append(d);print(json.dumps(d),flush=True)
    curves={}
    for mode in modes:
        curves[mode]=[]
        for n in counts:
            rows=[r for r in records if r['mode']==mode and r['iterations']==n]
            curves[mode].append(dict(iterations=n,seconds=statistics.median(r['seconds'] for r in rows),
                mse_to_truth=statistics.median(r['mse_to_truth'] for r in rows),
                peak_rss_kib=statistics.median(r['peak_rss_kib'] for r in rows)))
    # A symmetric, attainable quality target. Using a fixed late iterate's MSE
    # can reward overfitting; select the best common sampled reconstruction.
    target=max(min(r['mse_to_truth'] for r in rows) for rows in curves.values())*(1+args.quality_slack)
    equal_quality={mode:min((r for r in rows if r['mse_to_truth']<=target),key=lambda r:r['seconds']) for mode,rows in curves.items()}
    ctime=equal_quality['deconwolf-c']['seconds']
    speedups={mode:ctime/row['seconds'] for mode,row in equal_quality.items() if mode!='deconwolf-c'}
    throughput={mode:(rows[-1]['seconds']-rows[0]['seconds'])/(counts[-1]-counts[0]) if len(counts)>1 else None for mode,rows in curves.items()}
    data=np.fromfile(out/'input.f32',dtype='<f4').reshape(args.shape)
    result=dict(cpu_model=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown'),
        matched_parameters=dict(floor=.01,offset=0.,sensitivity_cutoff=.01,initialization='flat, preserving each implementation definition',boundary='expanded latent domain with normalized missing observations',precision='f32'),
        numerical_differences=['C flat value uses observed sum / expanded voxel count; Blockflow uses observation mean', 'C SHB and Blockflow use different iteration/extrapolation indexing', 'C extrapolation is floored at background; Blockflow clamps extrapolation at zero', 'C RL uses 1e-6 ratios outside observations; Blockflow uses zero'],
        recorded_date=time.strftime('%Y-%m-%d',time.gmtime()),shape=args.shape,psf_shape=args.psf_shape,
        method=args.method,requested_threads=args.threads,repeats=args.repeats,counts=counts,
        original_revision=run(['git','-C',str(source),'rev-parse','HEAD'],capture_output=True).stdout.strip(),
        original_tracked_diff=run(['git','-C',str(source),'diff','--stat'],capture_output=True).stdout.strip(),
        fftw_version=run(['pkg-config','--modversion','fftw3f'],capture_output=True).stdout.strip(),
        blockflow_build='standard Cargo --release; runtime FFT SIMD dispatch; no target-cpu=native or LTO override',
        blockflow_git_revision=run(['git','-C',str(repo),'rev-parse','HEAD'],capture_output=True).stdout.strip(),
        blockflow_source_sha256={str(path.relative_to(repo)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted([*(repo/'src/ops/deconvolution').glob('*.rs'),repo/'Cargo.toml',
                repo/'examples/deconvolution-ome-zarr/src/bin/deconvolution_bench.rs',Path(__file__).resolve()])},
        blockflow_binary_sha256=hashlib.sha256(own.read_bytes()).hexdigest(),
        compiler=run(['cc','--version'],capture_output=True).stdout.splitlines()[0],
        rustc=run(['rustc','--version'],capture_output=True).stdout.strip(),host_platform=platform.platform(),
        build_options=['Release','ENABLE_GPU=OFF','ENABLE_NATIVE_OPTIMIZATION=ON','FFTW_MEASURE','LTO as enabled by upstream CMake'],
        link_command=link,warmups=warm,curves=curves,equal_quality_target_mse=target,
        quality_slack=args.quality_slack,equal_quality=equal_quality,
        original_over_blockflow_equal_quality_speedups=speedups,incremental_seconds_per_requested_iteration=throughput,
        observed_input_mse=float(np.mean((data.astype(np.float64)-truth)**2)),
        scope='Native unmodified C solver objects versus Blockflow resident solver; setup included, fixture/result I/O excluded; FFTW_MEASURE wisdom primed before repeated runs. Cache I/O alone is redirected. Whole Blockflow uses one active worker; tiled mode uses up to requested workers. CPU only, not OpenCL/GPU.',records=records)
    result['quality_target_beats_noisy_input'] = target < result['observed_input_mse']
    if args.method == 'shb' and 1 in counts:
        c1=np.fromfile(out/'deconwolf-c-1-0.f32',dtype='<f4')
        result['original_shb_one_count_output_range']=float(np.ptp(c1))
        if 2 in counts:
            c2=np.fromfile(out/'deconwolf-c-2-0.f32',dtype='<f4')
            b1=np.fromfile(out/'blockflow-whole-1-0.f32',dtype='<f4')
            result['original_shb_two_counts_vs_blockflow_one_rmse']=float(np.sqrt(np.mean((c2.astype(np.float64)-b1)**2)))
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['records','link_command']},indent=2))

if __name__=='__main__':main()
