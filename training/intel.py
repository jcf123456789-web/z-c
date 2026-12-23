"""OpenVINO inference from the same NPZ. GPU only, no implicit CPU fallback."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent/'.ov'))
import openvino as ov
from openvino import opset13 as op
import numpy as np

def build(weights):
    p={k:op.constant(v) for k,v in weights.items()}
    x,s,g=[op.parameter((1,*shape),np.float32) for shape in [(40,24,24),(8,512),(12,)]]
    def f(t):return op.constant(np.float32(t))
    def tr(a,*axes):return op.transpose(a,list(axes))
    def rs(a,*shape):return op.reshape(a,list(shape),False)
    def li(a,k):
        z=op.matmul(a,p[k],False,True)
        return z+p[k+'.b'] if k+'.b' in p else z
    def conv(a,k,stride=1,pad=0,groups=False):
        n=weights[k].ndim-2
        fn=op.group_convolution if groups else op.convolution
        w=rs(p[k],96,1,1,3,3) if groups else p[k]
        return fn(a,w,[stride]*n,[pad]*n,[pad]*n,[1]*n)+rs(p[k+'.b'],1,-1,*([1]*n))
    def norm(a,k,head=False):
        w=rs(p[k],1,8,1,32) if head else p[k]
        return (a/op.sqrt(op.reduce_mean(a*a,[-1],True)+f(1e-6)))*w
    def mlp(a,k):
        u,v=op.split(li(a,k+'in'),np.int64(-1),2).outputs()
        return li(op.multiply(op.swish(u),v),k+'out')
    def block(a,k):
        z=tr(conv(tr(a,0,3,1,2),k,1,1,True),0,2,3,1)
        return a+mlp(norm(z,k+'n'),k)
    skip=norm(tr(conv(x,'stem',1,1),0,2,3,1),'stemn')
    skip=block(block(skip,'l0'),'l1')
    spatial=norm(rs(tr(conv(tr(skip,0,3,1,2),'down',2),0,2,3,1),1,144,256),'downn')
    z=s
    for i,(stride,pad) in enumerate([(2,2),(4,2),(4,2),(4,0)]):
        z=tr(op.swish(norm(tr(conv(z,'s'+str(i),stride,pad),0,2,1),'sn'+str(i))),0,2,1)
    scores=li(tr(z,0,2,1),'score')+p['pos']
    a=op.concat([op.concat([rs(p['val'],1,1,256),rs(li(g,'global'),1,1,256),scores],1)+p['type'],spatial],1)
    coords=np.indices((12,12)).reshape(2,-1).T
    angle=np.pad((coords[:,:,None]*10000.**(-np.arange(8)/8)).reshape(144,16),((6,0),(0,0)))
    co,si=[op.constant(fn(angle).astype(np.float32)) for fn in (np.cos,np.sin)]
    def rope(a):
        u,v=[op.gather(a,np.arange(i,32,2,dtype=np.int64),np.int64(3)) for i in range(2)]
        return rs(op.concat([op.unsqueeze(b,[4]) for b in (u*co-v*si,u*si+v*co)],4),1,8,150,32)
    for i in range(5):
        k='t'+str(i)
        q,h,v=[tr(rs(y,1,150,8,32),0,2,1,3) for y in op.split(li(norm(a,k+'a'),k+'qkv'),np.int64(-1),3).outputs()]
        q,h=rope(norm(q,k+'q',True)),rope(norm(h,k+'k',True))
        att=op.softmax(op.matmul(q,h,False,True)*f(32**-.5),-1)
        z=op.matmul(att,v,False,False)
        a=a+li(rs(tr(z,0,2,1,3),1,150,256),k+'o')
        a=a+mlp(norm(a,k+'b'),k)
    a=norm(a,'final')
    take=lambda ids:op.gather(a,np.array(ids,np.int64),np.int64(1))
    val=li(op.swish(li(rs(take([0]),1,256),'vh')),'value')
    wait=li(rs(take([0,1]),1,512),'pass')
    up=rs(li(take(range(6,150)),'up'),1,12,12,96,2,2)
    up=rs(tr(up,0,1,4,2,5,3),1,24,24,96)
    z=block(li(op.concat([skip,up],-1),'merge'),'l2')
    moves=rs(tr(li(norm(z,'last'),'move'),0,3,1,2),1,-1)
    core=ov.Core()
    model=ov.Model([op.concat([moves,wait],1),val],[x,s,g])
    compiled=core.compile_model(model,'GPU',{'INFERENCE_PRECISION_HINT':'f32'})
    print(core.get_property('GPU','FULL_DEVICE_NAME'),compiled.get_property('EXECUTION_DEVICES'),flush=True)
    def infer(x,s,g,mask):
        out=compiled([x,s,g])
        return np.where(mask,out[0],-1e9),out[1]
    return infer


