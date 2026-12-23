"""Independent upstream legality/terminal cross-check of native preflight, by replay."""
from gameio import *
from dataset import Corpus
import argparse,time,json
def one(grid,moves,T,winner,capture):
    def tick(c,a):
        state,ok=c
        t=state.time
        actions=jax.vmap(decode)(a.astype(j.int32))
        wait,r,col,d,split=actions.T
        p=j.arange(2)
        src=state.ownership[p,r,col] & (state.armies[r,col]>1)
        dest=action.DIRECTIONS[d]+j.stack([r,col],1)
        inside=((dest>=0)&(dest<24)).all(1)
        passable=state.passable[dest[:,0],dest[:,1]]
        legal=((wait==1)|(src&inside&passable)).all()
        ns,info=game.step(state,actions,general_trade=True)
        expected=j.where((t==T-1)&(capture==1),winner,-1)
        return (ns,ok&((t>=T)|(legal&(info.winner==expected)))),None
    (_,ok),_=jax.lax.scan(tick,(game.create_initial_state(grid),j.bool_(True)),moves)
    return ok
check=jax.jit(jax.vmap(one))
def run(c,ids,batch):
    start=time.perf_counter()
    ids=sorted(ids,key=lambda i:c.meta[i,1])
    bad=[]
    for k in range(0,len(ids),batch):
        part=ids[k:k+batch]
        padded=part+[part[-1]]*(batch-len(part))
        offsets,t,h,w,z,cap=c.meta[padded].T
        grid=np.stack([c.data[o:o+288].view('i1').reshape(24,24) for o in offsets]).astype('i4')
        # One compiled length. A shorter completed game is ignored beyond its record.
        moves=np.full((batch,1500,2),4608,'<u2')
        for u,(o,length) in enumerate(zip(offsets,t)):
            moves[u,:length]=c.data[o+288:o+288+2*length].reshape(-1,2)
        ok=np.asarray(check(grid,moves,t,z,cap))
        bad.extend(c.ids[i] for i,v in zip(part,ok) if not v)
        if k%(batch*10)==0:print(k+len(part),len(bad),round(time.perf_counter()-start,2),flush=True)
    return bad
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=1000)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--corpus',default='corpus')
    args=p.parse_args()
    c=Corpus(ROOT/args.corpus)
    rng=np.random.default_rng(37)
    ids=rng.choice(len(c.meta),args.n,replace=False) if args.n else np.arange(len(c.meta))
    bad=run(c,ids,args.batch)
    print(json.dumps(dict(n=len(ids),ticks=int(c.meta[ids,1].sum()),failed=bad)))
    if bad:raise SystemExit(1)
