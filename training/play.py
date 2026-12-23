"""Closed loop on replay starting boards, without replay moves or hidden observations."""
from gameio import *
import network, argparse, json, time

def jax_infer(p):
    compiled=jax.jit(network.forward)
    weights=jax.tree.map(j.asarray,p)
    return lambda *a:tuple(map(np.asarray,compiled(weights,*a)))

class Agent:
    def __init__(self,infer,h,w,seat):
        self.infer,self.h,self.w,self.seat=infer,h,w,seat
        self.mem=blank()
    def act(self,obs,check=None):
        inputs,self.mem=observe(obs,self.mem,self.h,self.w,self.seat)
        batch=[np.asarray(x)[None] for x in inputs]
        start=time.perf_counter()
        logits,v=self.infer(*batch)
        ms=(time.perf_counter()-start)*1000
        assert np.isfinite(logits).all() and np.isfinite(v).all()
        err=0.
        if check:
            ref=check(*batch)
            err=max(float(np.abs(a-b).max()) for a,b in zip((logits,v),ref))
            if err>1e-3 or logits.argmax()!=ref[0].argmax():raise ValueError(('parity',err,logits.argmax(),ref[0].argmax()))
        i=int(logits.argmax())
        assert batch[-1][0,i]
        return decode(j.int32(i)),ms,err

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backend',choices=['intel','jax'],default='intel')
    ap.add_argument('--weights',default='bc.npz')
    ap.add_argument('--data',default='smoke')
    ap.add_argument('--ticks',type=int,default=60)
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--trace',default='actions.jsonl')
    args=ap.parse_args()
    p=network.load(ROOT/args.weights)
    reference=jax_infer(p)
    if args.backend=='intel':
        import intel
        infer=intel.build(p)
    else:infer=reference
    with open(ROOT/args.trace,'w') as out:
        for file in sorted((ROOT/args.data).glob('*.game.npz')):
            with np.load(file) as f:
                state=game.create_initial_state(j.asarray(f['grid']))
                agents=[Agent(infer,int(f['h']),int(f['w']),i) for i in range(2)]
            times=[]; errors=[]; moves=[0,0]; half=0
            for t in range(args.ticks):
                actions=[]
                for i,agent in enumerate(agents):
                    obs=game.get_observation(state,i)
                    m,ms,err=agent.act(obs,reference if args.check else None)
                    wait,r,c,d,split=map(int,m)
                    if not wait:
                        assert bool(action.compute_valid_move_mask_obs(obs)[r,c,d])
                        moves[i]+=1
                        half+=split
                    actions.append(m)
                    times.append(ms);errors.append(err)
                state,info=game.step(state,j.stack(actions),general_trade=True)
                print(json.dumps(dict(map=file.name,t=t,actions=np.asarray(actions).tolist(),land=info.land.tolist(),army=info.army.tolist())),file=out)
                if int(info.winner)>=0:break
            print(dict(map=file.name,winner=int(info.winner),ticks=t+1,moves=moves,half=half,land=info.land.tolist(),max_error=max(errors) if args.check else None,mean_ms=np.mean(times).item(),p95_ms=np.percentile(times,95).item()),flush=True)
            if not all(moves):raise RuntimeError('no movement')
if __name__=='__main__':main()

