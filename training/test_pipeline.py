"""CPU-safe smoke checks. No optimizer updates or backward passes are executed."""
from fit import *
from dataset import grid_at,rotate_grid,rotate_action
from symmetry import transform
from types import SimpleNamespace
import tempfile

def run():
    for f in (ROOT/'smoke').glob('*.game.npz'):
        with np.load(f) as npz:
            grid=npz['grid'].astype(np.int8)
            moves=npz['moves']
            h,w=int(npz['h']),int(npz['w'])
            z=int(npz['winner'])
        def encode(a):
            wait,r,c,d,half=a.transpose(2,0,1)
            return np.where(wait!=0,4608,(d+half*4)*576+r*24+c).astype(np.uint16)
        data=j.asarray(np.concatenate((grid.view(np.uint16).ravel(),encode(moves).ravel())))
        assert np.array_equal(grid_at(data,0),grid)
        for d in range(8):
            g,a,H,W=transform(grid,moves,h,w,d)
            new,y,x=rotate_grid(j.asarray(grid),h,w,j.int32(d))
            assert H==y and W==x and np.array_equal(new,g)
            assert np.array_equal(encode(a),rotate_action(j.asarray(encode(moves),j.int32),h,w,j.int32(d)))
    print('24 D4 grid/action checks passed')
    meta=j.array([[0,len(moves),h,w,z,1]],j.int32)
    v=j.array([[0,0],[0,1],[0,0]],j.int32)
    sizes=j.ones(3,j.int32)
    key=jax.random.PRNGKey(37)
    bucket=slots(8)
    c=jax.jit(start_stream,static_argnums=(6,))(data,meta,v,sizes,key,bucket,True)
    make=jax.jit(collect_block,static_argnums=(7,8))
    c,b=make(data,meta,v,sizes,c,key,bucket,4,True)
    assert bool(b[6].all()) and b[0].shape==(32,40,24,24)
    print('observations and masks passed')
    # Validate training shape without allocating model activations or running any updates.
    args=SimpleNamespace(lanes=8,length=4,batch=8,blocks=5)
    tx,step=build(args)
    n=GenNet(jax.tree.map(j.asarray,network.init()))
    opt=tx.init(n)
    result=jax.eval_shape(step,n,n,opt,b,key)
    print('abstract step',result[1])
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path=Path(tmp)/'state.eqx'
        tree=(7,.123,n,opt,key,c)
        save(path,tree)
        recovered=eqx.tree_deserialise_leaves(path,(0,float('inf'),n,opt,key,c))
        for u,v in zip(jax.tree.leaves(tree),jax.tree.leaves(recovered)):assert np.array_equal(u,v)
        print('checkpoint roundtrip passed')
    print('no updates executed')
if __name__=='__main__':run()
