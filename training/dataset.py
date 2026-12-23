"""File-backed uint16 trajectories. JAX accepts compact bytes, never dense per-game frames."""
from pathlib import Path
import numpy as np,json
from split import digest
from gameio import game,j,jax,action,decode,features,blank

class Corpus:
    def __init__(self,folder,check=True):
        self.folder=Path(folder)
        self.manifest=json.loads((self.folder/'manifest.json').read_text())
        if check:
            for f,sha in self.manifest['sha256'].items():
                if digest(self.folder/f)!=sha:raise ValueError(f'Corrupt corpus {f}')
        self.data=np.memmap(self.folder/'data.bin',mode='r',dtype='<u2')
        self.meta=[]
        self.ids=[]
        self.groups={s:[[],[],[]] for s in ('train','val','test')}
        self.splits={s:[] for s in self.groups}
        with open(self.folder/'index.tsv',encoding='utf8') as ix:
            for i,line in enumerate(ix):
                k,o,t,h,w,z,v,end,sha,labels,s=line.split()
                self.ids.append(k)
                self.meta.append((int(o)//2,int(t),int(h),int(w),int(z),int(end=='capture')))
                self.splits[s].append(i)
                for view in labels.split(','):
                    self.groups[s]['ABC'.index(view[0])].append((i,int(view[1])))
        self.meta=np.array(self.meta,np.int32)
        if len(set(self.ids))!=len(self.ids):raise ValueError('duplicate ID')
    def device(self):
        return j.asarray(self.data),j.asarray(self.meta)
    def lanes(self,split='train'):
        # Separate columns so sampling never crosses a bucket boundary.
        views=self.groups[split]
        if not all(views):raise ValueError('missing category')
        return j.asarray(np.concatenate(views),j.int32),j.array([len(v) for v in views],j.int32)

def grid_at(data,off):
    words=jax.lax.dynamic_slice(data,(off,),(288,))
    return j.stack([words&255,words>>8],1).astype(j.int8).astype(j.int32).reshape(24,24)

def rotate_grid(grid,h,w,d):
    # Inverse map valid output coordinates into the original rectangle.
    y,x=j.indices((24,24))
    rot=d%4
    H,W=j.where(rot%2,w,h),j.where(rot%2,h,w)
    r=j.choose(rot,j.stack([y,x,h-1-y,h-1-x]),mode='clip')
    c=j.choose(rot,j.stack([x,w-1-y,w-1-x,y]),mode='clip')
    c=j.where(d>=4,w-1-c,c)
    return j.where((y<H)&(x<W),grid[r,c],-2),H,W

def rotate_action(i,h,w,d):
    y,x=(i%576)//24,i%24
    x=j.where(d>=4,w-1-x,x)
    rot=d%4
    r=j.choose(rot,j.stack([y,w-1-x,h-1-y,x]),mode='clip')
    c=j.choose(rot,j.stack([x,y,w-1-x,h-1-y]),mode='clip')
    direction=i//576%4
    direction=j.where((d>=4)&(direction>=2),direction^1,direction)
    newdir=j.array([[0,1,2,3],[2,3,1,0],[1,0,3,2],[3,2,0,1]])[rot,direction]
    return j.where(i==4608,4608,(i//2304*4+newdir)*576+r*24+c)

def init_one(data,meta,index,d):
    off,T,h,w,z,capture=meta[index]
    grid,H,W=rotate_grid(grid_at(data,off),h,w,d)
    return game.create_initial_state(grid),blank(),H,W

def tick_one(data,meta,state,mem,H,W,index,d,seat):
    off,T,h,w,z,capture=meta[index]
    t=state.time
    actions=jax.lax.dynamic_slice(data,(off+288+2*t,),(2,)).astype(j.int32)
    ids=rotate_action(actions,h,w,d)
    inputs,mem=features(game.get_observation(state,seat),mem,H,W,seat)
    new,info=game.step(state,jax.vmap(decode)(ids),general_trade=True)
    target=ids[seat]
    done=t+1==T
    valid=inputs[3][target] & (info.winner==j.where(done & (capture==1),z,-1))
    return new,mem,done,(*inputs,target,j.where(z==seat,1.,-1.),valid)

def choose(key,bucket,views,sizes,augment):
    a,b,c=jax.random.split(key,3)
    start=j.cumsum(sizes)-sizes
    idx=jax.random.randint(a,bucket.shape,0,sizes[bucket])+start[bucket]
    pairs=views[idx]
    d=jax.random.randint(b,bucket.shape,0,8) if augment else j.zeros_like(bucket)
    # 75% expert perspective, 25% opposite for an unbiased value estimate via weights.
    expert=jax.random.uniform(c,bucket.shape)<.75
    seat=j.where(expert,pairs[:,1],1-pairs[:,1])
    return pairs[:,0],d,seat,expert

def start_stream(data,meta,views,sizes,key,bucket,augment=True):
    ix,d,p,expert=choose(key,bucket,views,sizes,augment)
    return (*jax.vmap(init_one,(None,None,0,0))(data,meta,ix,d),ix,d,p,expert)

def collect_block(data,meta,views,sizes,carry,key,bucket,length,augment=True):
    def tick(c,k):
        state,mem,H,W,ix,d,p,expert=c
        ns,nm,done,out=jax.vmap(tick_one,(None,None,0,0,0,0,0,0,0))(data,meta,state,mem,H,W,ix,d,p)
        cont=(ns,nm,H,W,ix,d,p,expert)
        def reset(_):
            fresh=start_stream(data,meta,views,sizes,k,bucket,augment)
            return jax.tree.map(lambda a,b:j.where(done.reshape(-1,*([1]*(a.ndim-1))),a,b),fresh,cont)
        c=jax.lax.cond(done.any(),reset,lambda _:cont,None)
        x,s,g,mask,a,z,ok=out
        return c,(x.astype(j.bfloat16),s.astype(j.bfloat16),g.astype(j.bfloat16),mask,a,z,ok,expert,bucket,state.time)
    c,b=jax.lax.scan(tick,carry,jax.random.split(key,length))
    return c,jax.tree.map(lambda x:x.reshape(-1,*x.shape[2:]),b)

