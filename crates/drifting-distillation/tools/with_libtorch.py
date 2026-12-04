#!/usr/bin/env python3
"""Run a command with this interpreter's pinned PyTorch/LibTorch installation.

Example: /path/to/venv/bin/python tools/with_libtorch.py cargo test --release
"""
import os
from pathlib import Path
import shutil
import sys
import torch

if torch.__version__.split('+')[0] != '2.10.0':
    raise SystemExit(f'Expected PyTorch 2.10.0, got {torch.__version__}')
if len(sys.argv)<2:
    raise SystemExit('Usage: python tools/with_libtorch.py COMMAND [ARG ...]')
libdirs=[str(Path(torch.__file__).parent/'lib')]
for root in sys.path:
    if root:
        libdirs.extend(str(p) for p in (Path(root)/'nvidia').glob('*/lib') if p.is_dir())
env=os.environ.copy()
env['LIBTORCH_USE_PYTORCH']='1'
env['PYTHON_SYS_EXECUTABLE']=sys.executable
env['VIRTUAL_ENV']=sys.prefix
env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env.get('PATH','')
env['LD_LIBRARY_PATH']=os.pathsep.join(dict.fromkeys(libdirs))+os.pathsep+env.get('LD_LIBRARY_PATH','')
if 'CXX' not in env and shutil.which('clang++'): env['CXX']='clang++'
os.execvpe(sys.argv[1],sys.argv[1:],env)
