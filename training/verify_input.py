"""Exercise device replay with actual corpus and label validation. No training."""
from evaluate import panel
from fit import *

def run():
    c=Corpus(ROOT/'corpus')
    data,meta=c.device()
    views,sizes=c.lanes()
    key=jax.random.PRNGKey(18)
    bucket=slots(12)
    init=jax.jit(start_stream,static_argnums=(6,))
    make=jax.jit(collect_block,static_argnums=(7,8))
    carry=init(data,meta,views,sizes,key,bucket,True)
    zeros=0
    for i in range(25):
        key,sub=jax.random.split(key)
        carry,b=make(data,meta,views,sizes,carry,sub,bucket,32,True)
        assert bool(b[6].all())
        zeros+=int((b[-1]==0).sum())
        assert bool(j.isfinite(b[0]).all())
    assert zeros>12
    print('9600 observations checked, resets',zeros-12)
    ids,p=np.array([g[0] for g in c.groups['val']],np.int32).T
    ts=np.array([3,15,65,120],np.int32)
    b=jax.jit(panel)(data,meta,j.array(ids.repeat(2)),j.array(np.stack([p,1-p],1).ravel()),j.array(np.arange(3).repeat(2),j.int32),j.array(ts))
    assert bool(b[6].all())
    n=GenNet(jax.tree.map(j.asarray,network.init()))
    rows=np.asarray(jax.jit(metrics)(n,b))
    assert np.all(rows[::2,4]==-rows[1::2,4])
    assert np.all(rows[::2,5]==1) and np.all(rows[1::2,5]==0)
    print('inference only:',score(rows,paired=True))
if __name__=='__main__':run()
