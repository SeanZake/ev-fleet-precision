"""Random-start simulated annealing on the CSV actually sent to the prototype."""
import csv
import numpy as np
from make_pool import HERE, CASES, read
from experiment import WIDTHS

SEEDS=(401,402,403)
READS=32
SWEEPS=160


def anneal(q,groups,seed):
    rng=np.random.default_rng(seed)
    n=len(q)
    q=q/np.abs(q).max()
    diag=np.diag(q).copy()
    w=q+q.T
    np.fill_diagonal(w,0)
    state=rng.integers(0,2,(READS,n),dtype=np.int8)
    field=diag+state@w
    batch=np.arange(READS)
    for temp in np.geomspace(.30,.00001,SWEEPS):
        for _ in range(n):
            if rng.random()<.50:
                i=rng.integers(n,size=READS)
                step=1-2*state[batch,i]
                delta=step*field[batch,i]
                accept=np.log(np.maximum(rng.random(READS),1e-300))*temp < -delta
                state[batch,i]+=step*accept
                field+=(step*accept)[:,None]*w[i]
            else:
                g=groups[rng.integers(len(groups))]
                current=state[:,g]
                possible=(current.min(axis=1)==0)&(current.max(axis=1)==1)
                # Given this vehicle's occupancy, the move and its reverse have equal probability.
                i=g[(rng.random(current.shape)+2*current).argmax(axis=1)]
                j=g[(rng.random(current.shape)-2*current).argmax(axis=1)]
                delta=-field[batch,i]+field[batch,j]-w[i,j]
                accept=possible & (np.log(np.maximum(rng.random(READS),1e-300))*temp < -delta)
                state[batch,i]-=accept
                state[batch,j]+=accept
                field+=accept[:,None]*(w[j]-w[i])
        assert np.allclose(field,diag+state@w,atol=2e-11,rtol=0)
    return ["".join(str(x) for x in row) for row in state]


if __name__=="__main__":
    from collections import Counter
    dest=HERE/"results"/"software_raw.csv"
    with dest.open("w",newline="",encoding="ascii") as f:
        writer=csv.writer(f)
        writer.writerow(["matrix","submission","bitstring","count"])
        for name in CASES:
            p=read(HERE/"results"/name/"pool.json")
            groups=[np.array([i for i,r in enumerate(p["candidates"]) if r["vehicle"]==v])
                    for v in range(1,p["vehicles"]+1)]
            d=read(HERE/"results"/name/"exact.json")
            for b in WIDTHS:
                file=d["encodings"][str(b)]["file"]
                q=np.loadtxt(HERE/"UPLOAD"/file,delimiter=",")
                for seed in SEEDS:
                    for bits,count in sorted(Counter(anneal(q,groups,seed)).items()):
                        writer.writerow([file,f"SA-{seed}",bits,count])
                    f.flush()
                    print(file,seed,flush=True)
