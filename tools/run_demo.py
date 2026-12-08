"""Run the fixture-only demo without provider credentials or paid calls."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes',type=float,default=.5)
    args=parser.parse_args()
    if not .5 <= args.minutes <= 5: parser.error('Use a short demo duration between 0.5 and 5 minutes.')
    command=[sys.executable,'-m','factory','--data-dir',str(ROOT/'data/demo'),'demo',
             '--minutes',str(args.minutes),'--width','640','--height','360','--graphics','ffmpeg',
             '--topic','An illustrated guide to a well-organized workspace']
    subprocess.run(command,cwd=ROOT/'video-factory-app',check=True)
    exports=sorted((ROOT/'data/demo/projects').glob('*/exports/*.mp4'),key=lambda p:p.stat().st_mtime)
    if exports: print(f'\nFixture demo video: {exports[-1]}')
if __name__=='__main__': main()
