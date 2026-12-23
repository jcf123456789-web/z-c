"""Small on-policy self-play baseline. Draw at time limit, bootstrap at rollout cuts."""
from train import GenNet,value_loss,network,eqx,optax
from gameio import *
import argparse,time

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='smoke')
    ap.add_argument('--init',default='bc.npz')
    ap.add_argument('--out',default='ppo')
    ap.add_argument('--envs',type=int,default=1)
    ap.add_argument('--steps',type=int,default=8)
    ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--iters',type=int,default=2)
    ap.add_argument('--limit',type=int,default=1500)
    ap.add_argument('--seed',type=int,default=71)
    ap.add_argument('--bf16',action='store_true')
    args=ap.parse_args()
    if jax.default_backend()!='gpu' or 'NVIDIA' not in jax.devices()[0].device_kind.upper():raise RuntimeError('CUDA required')
    n=args.envs
    N=2*n*args.steps
    if min(n,args.steps,args.batch,args.iters,args.limit)<1 or N%args.batch:raise ValueError('batch must divide rollout')
    maps=[]
    for file in sorted((ROOT/args.data).glob('*.game.npz')):
        with np.load(file) as f:maps.append((f['grid'],f['h'],f['w']))
    grids,hs,ws=map(j.stack,zip(*maps))
    pool=jax.vmap(game.create_initial_state)(grids)
    key=jax.random.key(args.seed)
    key,k=jax.random.split(key)
    idx=jax.random.randint(k,(n,),0,len(maps))
    empty=jax.tree.map(lambda a:j.broadcast_to(a,(2*n,*a.shape)),blank())
    carry=(jax.tree.map(lambda a:a[idx],pool),idx,empty)
    anchor=net=ema=GenNet(jax.tree.map(j.asarray,network.load(ROOT/args.init)))
    tx=optax.chain(optax.clip_by_global_norm(.267),optax.adamw(5e-5))
    state=tx.init(net)
    def see(c):
        states,idx,mem=c
        obs=jax.vmap(game.get_observations)(states)
        flat=jax.tree.map(lambda x:x.reshape(2*n,*x.shape[2:]),obs)
        return jax.vmap(features)(flat,mem,j.repeat(hs[idx],2),j.repeat(ws[idx],2),j.arange(2*n)%2)
    def value(v):
        return jax.nn.softmax(v)@j.linspace(-1.5875,1.5875,128)
    def logp(lp,a):
        return j.take_along_axis(lp,a[:,None],axis=1)[:,0]
    @jax.jit
    def rollout(net,c,key,pool):
        def tick(c,k):
            states,idx,mem=c
            inputs,mem=see(c)
            logits,v=net(*inputs,args.bf16)
            k1,k2=jax.random.split(k)
            a=jax.random.categorical(k1,logits)
            act=jax.vmap(decode)(a).reshape(n,2,5)
            states,info=jax.vmap(lambda s,m:game.step(s,m,general_trade=True))(states,act)
            end=(info.winner>=0)|(info.time>=args.limit)
            done=j.repeat(end,2)
            win=j.repeat(info.winner,2)
            r=j.where(win<0,0.,j.where(win==j.arange(2*n)%2,1.,-1.))
            idx=j.where(end,jax.random.randint(k2,(n,),0,len(maps)),idx)
            def reset(a,b,d):
                return j.where(d.reshape(-1,*([1]*(a.ndim-1))),b,a)
            states=jax.tree.map(lambda a,b:reset(a,b[idx],end),states,pool)
            mem=jax.tree.map(lambda a,b:reset(a,b,done),mem,empty)
            stored=tuple(y.astype(j.bfloat16) if args.bf16 and y.dtype==j.float32 else y for y in inputs)
            return (states,idx,mem),(stored,a,logp(jax.nn.log_softmax(logits),a),value(v),r,done)
        c,(obs,a,lp,v,r,d)=jax.lax.scan(tick,c,jax.random.split(key,args.steps))
        boot=value(net(*see(c)[0],args.bf16)[1])
        def gae(carry,x):
            adv,nv=carry
            val,rew,done=x
            adv=rew-val+(~done)*(nv+.9*adv)
            return (adv,val),adv
        _,adv=jax.lax.scan(gae,(j.zeros_like(boot),boot),(v,r,d),reverse=True)
        ret=adv+v
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        batch=jax.tree.map(lambda x:x.reshape(N,*x.shape[2:]),(obs,a,lp,adv,ret))
        return c,batch,d.sum()//2
    def loss(net,anchor,b):
        obs,a,old,adv,ret=b
        logits,v=net(*obs,args.bf16)
        lp=jax.nn.log_softmax(logits)
        ratio=j.exp(logp(lp,a)-old)
        pi=-j.minimum(ratio*adv,j.clip(ratio,.8,1.2)*adv).mean()
        vl=value_loss(v,ret)
        ref=jax.nn.log_softmax(anchor(*obs,args.bf16)[0])
        kl=(j.exp(lp)*(lp-ref)).sum(-1).mean()
        entropy=-(j.exp(lp)*lp).sum(-1).mean()
        return pi+.5*vl+.02*kl-.01*entropy,j.stack([pi,vl,kl,entropy])
    @jax.jit
    def update(net,ema,state,anchor,batch,key):
        def step(c,idx):
            net,ema,state=c
            b=jax.tree.map(lambda a:a[idx],batch)
            (_,metrics),grads=jax.value_and_grad(loss,has_aux=True)(net,anchor,b)
            updates,state=tx.update(grads,state,net)
            net=eqx.apply_updates(net,updates)
            return (net,optax.incremental_update(net,ema,.001),state),metrics
        return jax.lax.scan(step,(net,ema,state),jax.random.permutation(key,N).reshape(-1,args.batch))
    print(jax.devices())
    for i in range(args.iters):
        start=time.perf_counter()
        key,k1,k2=jax.random.split(key,3)
        carry,batch,ends=rollout(net,carry,k1,pool)
        (net,ema,state),metrics=update(net,ema,state,anchor,batch,k2)
        stats=np.asarray(metrics)
        jax.block_until_ready(net)
        if not np.isfinite(stats).all():raise FloatingPointError(stats)
        print(i+1,'episodes',int(ends),'pi value KL entropy',stats.mean(0),'env/s',round(N/2/(time.perf_counter()-start),2),flush=True)
    for suffix,model in [('',net),('-ema',ema)]:
        np.savez(ROOT/(args.out+suffix+'.npz'),**jax.device_get(model.weights))
if __name__=='__main__':main()
