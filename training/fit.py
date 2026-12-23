"""4090 BC training. Fixed-size device replay blocks, atomic exact restart at block boundaries."""
from train import GenNet,network,eqx,optax,value_loss
from gameio import *
from dataset import Corpus,start_stream,collect_block
import argparse,json,time,hashlib,math

def slots(n):
    a,b=round(n*.45),round(n*.6)
    return j.asarray([0]*a+[1]*(b-a)+[2]*(n-b),j.int32)

def save(path,tree):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:
        eqx.tree_serialise_leaves(f,tree)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)

def export(path,net):
    temp=path.with_suffix('.part')
    with temp.open('wb') as f:np.savez(f,**jax.device_get(net.weights))
    os.replace(temp,path)

def build(args):
    steps=args.blocks*args.lanes*args.length//args.batch
    lr=optax.warmup_cosine_decay_schedule(1.e-5,3.e-4,min(2000,max(1,steps//10)),steps,1.e-5)
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(lr,weight_decay=.01))
    def loss(net,b):
        x,s,g,mask,a,z,ok,expert,bucket,t=b
        logits,v=net(x,s,g,mask,True)
        ce=optax.softmax_cross_entropy_with_integer_labels(logits,a)
        use=expert & (mask.sum(1)>1)
        pi=(use*ce).sum()/j.maximum(use.sum(),1)
        # Correct the 3:1 selection probability, targeting equal weight for both seats.
        val=(value_loss(v,z,reduce=False)*j.where(expert,2/3,2.)).mean()
        return pi+.5*val,(pi,val)
    def update(n,ema,state,b,key):
        def one(c,idx):
            n,ema,state=c
            batch=jax.tree.map(lambda x:x[idx],b)
            (l,(pi,v)),grad=jax.value_and_grad(loss,has_aux=True)(n,batch)
            updates,state=tx.update(grad,state,n)
            n=eqx.apply_updates(n,updates)
            # Bias-free startup for EMA.
            step=state[1][0].count
            ema=optax.incremental_update(n,ema,j.maximum(.001,1./step))
            return (n,ema,state),j.stack([l,pi,v,optax.global_norm(grad)])
        idx=jax.random.permutation(key,args.lanes*args.length).reshape(-1,args.batch)
        return jax.lax.scan(one,(n,ema,state),idx)
    return tx,update

def metrics(n,b):
    x,s,g,mask,a,z,ok,expert,bucket,t=b
    logits,v=n(x,s,g,mask,True)
    ce=optax.softmax_cross_entropy_with_integer_labels(logits,a)
    phat=j.clip((jax.nn.softmax(v)@j.linspace(-1.5875,1.5875,128)+1)/2,0.,1.)
    hits=jax.lax.top_k(logits,3)[1]==a[:,None]
    return j.stack([ce,hits[:,0],hits.any(1),phat,z,expert,bucket,t,mask.sum(1)>1,ok],1)

def score(rows,paired=False):
    ce,one,three,p,z,expert,bucket,t,can,valid=rows.T
    if not valid.all() or not np.isfinite(rows).all():raise ValueError('invalid validation batch')
    use=(expert>0)&(can>0)
    result={}
    for i,label in enumerate(['A','B','C','all']):
        sel=use if label=='all' else use&(bucket==i)
        if not sel.any():continue
        result[label]=dict(n=int(sel.sum()),nll=float(ce[sel].mean()),top1=float(one[sel].mean()),top3=float(three[sel].mean()))
    weights=np.ones_like(z) if paired else np.where(expert,2/3,2.)
    y=(z+1)/2
    result['brier']=float(np.average((p-y)**2,weights=weights))
    result['ece']=float(sum(abs(np.sum(weights*((p*10).clip(0,9).astype(int)==b)*(p-y))) for b in range(10))/weights.sum())
    order=p.argsort()
    starts=np.r_[0,np.flatnonzero(np.diff(p[order]))+1]
    pos=np.add.reduceat((weights*y)[order],starts)
    neg=np.add.reduceat((weights*(1-y))[order],starts)
    result['auc']=float((pos*(np.cumsum(neg)-neg/2)).sum()/max(1.,pos.sum()*neg.sum()))
    return result

def main():
    ap=argparse.ArgumentParser()
    for name,default in [('lanes',128),('length',64),('batch',256),('blocks',2048),('save_every',32),('eval_every',128),('seed',37)]:
        ap.add_argument('--'+name.replace('_','-'),type=int,default=default)
    ap.add_argument('--stop-at',type=int)
    ap.add_argument('--run',default='run1')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--benchmark',action='store_true')
    ap.add_argument('--eval-only',choices=['val','test'])
    args=ap.parse_args()
    device=jax.devices()[0]
    if jax.default_backend()!='gpu' or '4090' not in device.device_kind:raise RuntimeError('Requires RTX 4090')
    if min(args.batch,args.length,args.blocks,args.save_every,args.eval_every)<1 or args.lanes<8 or args.lanes*args.length%args.batch or args.blocks<3:raise ValueError('invalid dimensions')
    run=ROOT/'runs'/args.run
    run.mkdir(parents=True,exist_ok=True)
    corpus=Corpus(ROOT/'corpus')
    data,meta=corpus.device()
    views,sizes=corpus.lanes()
    bucket=slots(args.lanes)
    config={k:v for k,v in vars(args).items() if k not in ('resume','eval_only','stop_at')}
    config['corpus']=corpus.manifest['sha256']
    config['code']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['network.py','train.py','fit.py','dataset.py','gameio.py']}
    cfg=run/'config.json'
    if args.eval_only or args.resume:
        if json.loads(cfg.read_text())!=config:raise ValueError('configuration, corpus or code changed')
    else:
        with cfg.open('x') as f:json.dump(config,f,indent=2)
    print(device,config,flush=True)
    net=GenNet(jax.tree.map(j.asarray,network.init(args.seed)))
    ema=net
    key=jax.random.PRNGKey(args.seed)
    key,k=jax.random.split(key)
    init=jax.jit(start_stream,static_argnums=(6,))
    carry=init(data,meta,views,sizes,k,bucket,True)
    make=jax.jit(collect_block,static_argnums=(7,8))
    @jax.jit
    def evaluate(n,b):
        idx=j.arange(args.lanes*args.length).reshape(-1,args.batch)
        def one(i):return metrics(n,jax.tree.map(lambda a:a[i],b))
        return jax.lax.map(one,idx).reshape(-1,10)
    def validate(model,split):
        # Repeat the identical 512-tick panel for every checkpoint.
        vv,ss=corpus.lanes(split)
        vk=jax.random.PRNGKey(901)
        vk,sub=jax.random.split(vk)
        stream=init(data,meta,vv,ss,sub,bucket,False)
        vals=[]
        for _ in range(math.ceil(512/args.length)):
            vk,sub=jax.random.split(vk)
            stream,b=make(data,meta,vv,ss,stream,sub,bucket,args.length,False)
            vals.append(np.asarray(evaluate(model,b)))
        return score(np.concatenate(vals))
    if args.eval_only:
        model=GenNet(jax.tree.map(j.asarray,network.load(run/'best.npz')))
        print(json.dumps(validate(model,args.eval_only)))
        return
    tx,step=build(args)
    update=jax.jit(step,donate_argnums=(0,1,2))
    # Keep initial net and EMA in distinct device buffers for donation.
    ema=jax.tree.map(j.copy,net)
    state=tx.init(net)
    best=float('inf')
    checkpoint=run/'latest.eqx'
    start=0
    if args.resume:
        start,best,net,ema,state,key,carry=eqx.tree_deserialise_leaves(checkpoint,(start,best,net,ema,state,key,carry))
    def report(row):
        print(json.dumps(row),flush=True)
        with (run/'metrics.jsonl').open('a') as f:print(json.dumps(row),file=f)
    stop=args.stop_at or args.blocks
    if not start<stop<=args.blocks:raise ValueError("invalid stop or already completed")
    rates=[]
    started=time.perf_counter()
    for i in range(start+1,stop+1):
        wall=time.perf_counter()
        key,sub,perm=jax.random.split(key,3)
        carry,batch=make(data,meta,views,sizes,carry,sub,bucket,args.length,True)
        if not bool(batch[6].all()):raise ValueError('engine or label mismatch, abort before update')
        (net,ema,state),stats=update(net,ema,state,batch,perm)
        stats=np.asarray(stats)
        jax.block_until_ready((net,ema,state))
        if not np.isfinite(stats).all():raise FloatingPointError(stats)
        sec=time.perf_counter()-wall
        frames=args.lanes*args.length
        rates.append(frames/sec)
        report(dict(block=i,frames=i*frames,seconds=sec,fps=rates[-1],metrics=stats.mean(0).tolist(),peak_bytes=(device.memory_stats() or {}).get('peak_bytes_in_use')))
        due=i%args.eval_every==0 or i==stop
        if i%args.save_every==0 and not due:
            save(checkpoint,(i,best,net,ema,state,key,carry))
        if due:
            val=validate(ema,'val')
            report(dict(block=i,val=val))
            if val['all']['nll']<best:
                best=val['all']['nll']
                export(run/'best.npz',ema)
            save(checkpoint,(i,best,net,ema,state,key,carry))
    if len(rates)>1:
        fps=float(np.median(rates[1:]))
        report(dict(warm_fps=fps,hours_per_100M=1e8/fps/3600,
                    wall_seconds_including_compile_eval_save=time.perf_counter()-started,
                    estimate_yuan_per_100M_at_1_88=1.88e8/fps/3600))
if __name__=='__main__':main()

