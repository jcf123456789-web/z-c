"""BC + balanced value warmup. Small runs use one verified game per batch."""
from gameio import *
import argparse, json, time
import equinox as eqx
import optax
import network
from symmetry import transform
from prepare import collect

class GenNet(eqx.Module):
    weights: dict
    def __call__(self,x,s,g,mask,bf16=False):
        if bf16:
            p,x,s,g=jax.tree.map(lambda z:z.astype(j.bfloat16),(self.weights,x,s,g))
        else:p=self.weights
        return network.forward(p,x,s,g,mask)

def value_loss(logits,z,reduce=True):
    edges=j.linspace(-1.6,1.6,129)
    mass=j.diff(jax.scipy.special.ndtr((edges-z[:,None])/.04),axis=-1)
    target=mass/j.maximum(mass.sum(-1,keepdims=True),1e-8)
    per=optax.softmax_cross_entropy(logits,target)
    return per.mean() if reduce else per

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=3)
    ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--seed',type=int,default=37)
    ap.add_argument('--data',default='smoke')
    ap.add_argument('--out',default='bc')
    ap.add_argument('--init')
    ap.add_argument('--d4',action='store_true')
    ap.add_argument('--bf16',action='store_true')
    args=ap.parse_args()
    if jax.default_backend()!='gpu' or 'NVIDIA' not in jax.devices()[0].device_kind.upper():raise RuntimeError('JAX CUDA unavailable')
    if args.batch%2 or args.batch<2 or args.steps<1:raise ValueError('need even batch and positive steps')
    rng=np.random.default_rng(args.seed)
    files=sorted((ROOT/args.data).glob('*.game.npz'))
    if not files:raise ValueError('run prepare.py first')
    net=GenNet(jax.tree.map(j.asarray,network.load(ROOT/args.init) if args.init else network.init(args.seed)))
    ema=net
    schedule=optax.warmup_cosine_decay_schedule(1e-5,3e-4,min(2000,args.steps//10),args.steps,1e-5) if args.steps>=10 else 1e-4
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(schedule,weight_decay=.01))
    state=tx.init(net)
    print(jax.devices(),sum(v.size for v in net.weights.values()),flush=True)
    def loss(n,b):
        x,s,g,mask,a,z=b
        logits,v=n(x,s,g,mask,args.bf16)
        # Paired perspectives for V. Clone the winner only in this smoke baseline.
        ce=optax.softmax_cross_entropy_with_integer_labels(logits,a)
        policy=(ce*(z>0)).sum()/j.maximum((z>0).sum(),1)
        val=value_loss(v,z)
        return policy+.5*val,(policy,val)
    @jax.jit
    def update(n,ema,state,b):
        (l,(policy,val)),grad=jax.value_and_grad(loss,has_aux=True)(n,b)
        updates,state=tx.update(grad,state,n)
        n=eqx.apply_updates(n,updates)
        ema=optax.incremental_update(n,ema,.001)
        return n,ema,state,j.stack((l,policy,val,optax.global_norm(grad)))
    @jax.jit
    def sample(grid,m,h,w,player,idx):
        return jax.tree.map(lambda v:v[idx],collect(grid,m,h,w,player))
    for step in range(args.steps):
        if step and step%len(files)==0:rng.shuffle(files)
        start=time.perf_counter()
        file=files[step%len(files)]
        with np.load(file) as f:
            grid,moves,h,w=transform(f['grid'],f['moves'],int(f['h']),int(f['w']),rng.integers(8) if args.d4 else 0)
            size=((len(moves)+511)//512)*512
            pad=np.zeros((size,2,5),np.int32)
            pad[:,:,0]=1
            pad[:len(moves)]=moves
            idx=rng.choice(np.arange(2,len(moves)),args.batch//2)
            parts=[sample(grid,pad,h,w,p,idx) for p in (int(f['winner']),1-int(f['winner']))]
        batch=tuple(j.concatenate(pair) for pair in zip(*parts))+(j.repeat(j.array([1.,-1.]),args.batch//2),)
        if not bool(j.all(batch[3][j.arange(args.batch),batch[4]])):raise ValueError('masked target')
        net,ema,state,metrics=update(net,ema,state,batch)
        metrics=np.asarray(metrics)
        if not np.isfinite(metrics).all() or metrics[-1]<=0:raise FloatingPointError(metrics)
        print(json.dumps(dict(step=step+1,game=file.name,loss=float(metrics[0]),policy=float(metrics[1]),value=float(metrics[2]),grad_norm=float(metrics[3]),sec=round(time.perf_counter()-start,3))),flush=True)
    for suffix,model in [('',net),('-ema',ema)]:
        np.savez(ROOT/(args.out+suffix+'.npz'),**jax.device_get(model.weights))
if __name__=='__main__':main()


