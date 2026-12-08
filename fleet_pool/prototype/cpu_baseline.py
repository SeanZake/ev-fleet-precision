"""Recompute 2,000 classical chains per submitted QUBO and record solve-only wall time."""
import csv
import json
import os
from collections import Counter
from pathlib import Path
import platform
import sys
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
OUT=Path(__file__).resolve().parent
BASE=OUT.parent
sys.path.insert(0,str(BASE))
import sample

if __name__=="__main__":
    sample.READS=250
    with (OUT/"cpu_batches.csv").open("w",newline="") as timing,(OUT/"cpu_reads.csv").open("w",newline="") as raw:
        tw=csv.writer(timing)
        rw=csv.writer(raw)
        tw.writerow(["matrix","seed","reads","seconds"])
        rw.writerow(["matrix","seed","bits","count"])
        for path in sorted((BASE/"UPLOAD").glob("*_ALNS100_J*.csv")):
            pool=json.loads((BASE/"results"/path.stem.split("_")[0]/"pool.json").read_text(encoding="utf8"))
            groups=[np.array([i for i,r in enumerate(pool["candidates"]) if r["vehicle"]==v]) for v in range(1,pool["vehicles"]+1)]
            q=np.loadtxt(path,delimiter=",")
            for seed in range(12031,12039):
                start=perf_counter()
                states=sample.anneal(q,groups,seed)
                elapsed=perf_counter()-start
                tw.writerow([path.stem,seed,len(states),elapsed])
                rw.writerows([path.stem,seed,b,n] for b,n in sorted(Counter(states).items()))
            timing.flush()
            raw.flush()
            print(path.stem,flush=True)
    (OUT/"cpu_env.json").write_text(json.dumps(dict(cpu=platform.processor(),python=sys.version,numpy=np.__version__,blas_threads_requested=1),indent=2),encoding="utf8")

