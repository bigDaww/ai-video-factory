"""Run existing service-mocked suites in separate processes to isolate package names."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
SUITES={'factory':'video-factory-app','voice':'voiceover-factory','gpu':'ai-video-factory'}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=['all',*SUITES],default='all')
    args=parser.parse_args()
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join(str(ROOT/x) for x in SUITES.values())
    env['VF_ROOT']=str(ROOT/'voiceover-factory')
    subprocess.run([sys.executable,str(ROOT/'tools/check_publication.py')],env=env,check=True)
    names=SUITES if args.suite=='all' else [args.suite]
    for name in names:
        print(f'\nRunning {name} tests',flush=True)
        subprocess.run([sys.executable,'-m','pytest','-q','--import-mode=importlib','tests'],
                       cwd=ROOT/SUITES[name],env=env,check=True)
    subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tools/tests')],check=True)
if __name__=='__main__': main()
