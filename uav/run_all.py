"""Reproduce all four dates using bundled measured inputs; no network or raw TIFF."""
from pathlib import Path
import subprocess,sys,argparse
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--jobs',type=int,default=1);a=ap.parse_args()
def run(day):
 folder=P/('date_'+day)
 subprocess.run([sys.executable,str(P/'run_uav.py'),'--input-dir',str(folder)],check=True)
 subprocess.run([sys.executable,str(P/'verify_uav.py'),'--input-dir',str(folder)],check=True)
with ThreadPoolExecutor(max_workers=max(1,a.jobs)) as ex:list(ex.map(run,['20260716','20260813','20260925','20261012']))
subprocess.run([sys.executable,str(P/'plot_four_dates.py')],check=True)
