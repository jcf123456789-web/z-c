"""All offline holdout games, paired seats at deterministic stratified sample ticks."""
from fit import *
from dataset import init_one,tick_one

def panel(data,meta,ids,seats,cats,ts):
    def one(i,seat):
        return init_one(data,meta,i,j.int32(0))
    c=jax.vmap(one)(ids,seats)
    def tick(c,t):
        state,mem,H,W=c
        ix=j.zeros_like(ids)
        ns,nm,done,out=jax.vmap(tick_one,(None,None,0,0,0,0,0,0,0))(data,meta,state,mem,H,W,ids,ix,seats)
        # Do not gather from subsequent records after the last action.
        def hold(a,b):return j.where((t+1>=meta[ids,1]).reshape(-1,*([1]*(a.ndim-1))),a,b)
        return (jax.tree.map(hold,state,ns),jax.tree.map(hold,mem,nm),H,W),out
    # Select one tick per stratum (same tick for both seats).
    def pick(c,t):
        st,first=c
        def body(k,s):return tick(s,k)[0]
        st=jax.lax.fori_loop(first,t,body,st)
        st,out=tick(st,t)
        return (st,t+1),out
    # All games in a panel use common ticks, clipped by holding final state.
    _,out=jax.lax.scan(pick,(c,j.int32(0)),ts)
    t=j.minimum(ts[:,None],meta[ids,1]-1)
    return jax.tree.map(lambda a:a.reshape(-1,*a.shape[2:]),(*out,(j.arange(len(ids))%2==0)[None]+j.zeros_like(t,dtype=bool),j.broadcast_to(cats,t.shape),t))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',default='bc')
    ap.add_argument('--split',choices=['val','test'],default='val')
    args=ap.parse_args()
    if jax.default_backend()!='gpu':raise RuntimeError('GPU only')
    corpus=Corpus(ROOT/'corpus')
    data,meta=corpus.device()
    model=GenNet(jax.tree.map(j.asarray,network.load(ROOT/'runs'/args.run/'best.npz')))
    items=sorted([(i,p,k) for k,views in enumerate(corpus.groups[args.split]) for i,p in views],key=lambda row:corpus.meta[row[0],1])
    make=jax.jit(panel)
    infer=jax.jit(metrics)
    rows=[]
    for start in range(0,len(items),16):
        actual=items[start:start+16]
        ids,p,cats=np.array(actual+[actual[-1]]*(16-len(actual)),np.int32).T
        T=int(np.median(corpus.meta[ids,1]))
        ts=((np.arange(8)+.5)*T/8).astype('i4')
        b=make(data,meta,j.array(ids.repeat(2)),j.array(np.stack([p,1-p],1).ravel()),j.array(cats.repeat(2)),j.array(ts))
        rows.append(np.asarray(infer(model,b)).reshape(8,32,10)[:,:len(actual)*2].reshape(-1,10))
    a=np.concatenate(rows)
    # Each pair was sampled once each, no inverse propensity needed.
    print(json.dumps(dict(split=args.split,games=len(corpus.splits[args.split]),views=len(items),metrics=score(a,paired=True)),indent=2))
if __name__=='__main__':main()
