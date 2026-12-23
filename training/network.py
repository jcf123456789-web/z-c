"""GenNet. One graph, OIHW weights, portable float32 checkpoints."""
import numpy as np

def init(seed=0):
    rng = np.random.default_rng(seed)
    p = {}
    def weight(k, out, inp, *kernel, bias=True, scale=1.):
        p[k] = rng.standard_normal((out,inp,*kernel), dtype=np.float32) * np.float32(scale / np.sqrt(inp*np.prod(kernel)))
        if bias:
            p[k+'.b'] = rng.standard_normal(out,dtype=np.float32)*.04 if kernel else np.zeros(out,np.float32)
    def norm(k,d):
        p[k] = np.ones(d,np.float32)
    def mlp(k,d,h):
        weight(k+'in',2*h,d,bias=False)
        weight(k+'out',d,h,bias=False,scale=.5)
    weight('stem',96,40,3,3)
    norm('stemn',96)
    for k in ('l0','l1','l2'):
        weight(k,96,1,3,3)
        norm(k+'n',96)
        mlp(k,96,192)
    weight('down',256,96,2,2)
    norm('downn',256)
    for i,(a,b,k) in enumerate([(8,64,5),(64,96,5),(96,128,5),(128,128,4)]):
        weight('s'+str(i),b,a,k)
        norm('sn'+str(i),b)
    weight('score',256,128)
    weight('global',256,12)
    for k,n in [('val',1),('type',6),('pos',4)]:
        p[k] = rng.standard_normal((n,256),dtype=np.float32)*.02
    for i in range(5):
        k = 't'+str(i)
        for s in ('a','b','q','k'):
            norm(k+s,256)
        weight(k+'qkv',768,256,bias=False)
        weight(k+'o',256,256,bias=False,scale=.5)
        mlp(k,256,576)
    norm('final',256)
    weight('up',384,256)
    weight('merge',96,192)
    norm('last',96)
    weight('move',8,96,scale=.1)
    weight('pass',1,512,scale=.1)
    weight('vh',256,256)
    weight('value',128,256,scale=.1)
    return p

def load(path):
    with np.load(path,allow_pickle=False) as f:
        p = dict(f)
    ref = init()
    if p.keys()!=ref.keys() or any(p[k].shape!=v.shape or not np.isfinite(p[k]).all() for k,v in ref.items()):
        raise ValueError('Invalid GenNet checkpoint')
    return p

def forward(p,x,s,g,mask):
    import jax.numpy as m
    import jax
    cat=m.concatenate
    tr=lambda a,*dims:m.transpose(a,dims)
    const=lambda a:m.asarray(a,dtype=x.dtype)
    def conv(a,k,stride=1,pad=0,groups=1):
        n=a.ndim-2
        b=jax.lax.conv_general_dilated(a,p[k],(stride,)*n,((pad,pad),)*n,feature_group_count=groups)
        return b+p[k+'.b'].reshape(1,-1,*([1]*n))
    silu=jax.nn.silu
    soft=lambda a:jax.nn.softmax(a.astype(m.float32),axis=-1).astype(a.dtype)
    fp=lambda a:a.astype(m.float32)
    B=x.shape[0]
    def linear(a,k):
        return a@p[k].T+p.get(k+'.b',0)
    def rms(a,k):
        w=p[k].reshape(a.shape[-1]) if a.shape[-1]!=32 else p[k].reshape(1,8,1,32)
        inv=(m.mean(fp(a)**2,-1,keepdims=True)+1e-6)**-.5
        return a*w*inv.astype(a.dtype)
    def mlp(a,k):
        b=linear(a,k+'in')
        h=b.shape[-1]//2
        return linear(silu(b[...,:h])*b[...,h:],k+'out')
    def block(a,k):
        z=tr(conv(tr(a,0,3,1,2),k,pad=1,groups=96),0,2,3,1)
        return a+mlp(rms(z,k+'n'),k)
    skip=rms(tr(conv(x,'stem',pad=1),0,2,3,1),'stemn')
    skip=block(block(skip,'l0'),'l1')
    spatial=rms(tr(conv(tr(skip,0,3,1,2),'down',2),0,2,3,1),'downn').reshape(B,144,256)
    for i,(stride,pad) in enumerate([(2,2),(4,2),(4,2),(4,0)]):
        z=tr(conv(s,'s'+str(i),stride,pad),0,2,1)
        s=tr(silu(rms(z,'sn'+str(i))),0,2,1)
    scores=linear(tr(s,0,2,1),'score')+p['pos']
    gl=linear(g,'global')[:,None,:]
    a=cat((cat((gl*0+p['val'],gl,scores),1)+p['type'],spatial),1)
    coords=np.indices((12,12)).reshape(2,-1).T
    angle=(coords[:,:,None]*10000.**(-np.arange(8)/8)).reshape(144,16)
    angle=np.pad(angle,((6,0),(0,0)))
    co,si=const(np.cos(angle)),const(np.sin(angle))
    def rope(b):
        u,v=b[...,::2],b[...,1::2]
        return m.stack((u*co-v*si,u*si+v*co),-1).reshape(B,8,150,32)
    for i in range(5):
        k='t'+str(i)
        qkv=linear(rms(a,k+'a'),k+'qkv').reshape(B,150,3,8,32)
        q,h,v=[tr(qkv[:,:,j],0,2,1,3) for j in range(3)]
        q,h=rope(rms(q,k+'q')),rope(rms(h,k+'k'))
        z=soft((q@tr(h,0,1,3,2))*(32**-.5))@v
        a=a+linear(tr(z,0,2,1,3).reshape(B,150,256),k+'o')
        a=a+mlp(rms(a,k+'b'),k)
    a=rms(a,'final')
    v=linear(silu(linear(a[:,0],'vh')),'value')
    wait=linear(a[:,:2].reshape(B,512),'pass')
    up=linear(a[:,6:],'up').reshape(B,12,12,96,2,2)
    up=tr(up,0,1,4,2,5,3).reshape(B,24,24,96)
    z=block(linear(cat((skip,up),-1),'merge'),'l2')
    moves=tr(linear(rms(z,'last'),'move'),0,3,1,2).reshape(B,-1)
    logits=fp(cat((moves,wait),1))
    return m.where(mask,logits,-1e9),fp(v)


