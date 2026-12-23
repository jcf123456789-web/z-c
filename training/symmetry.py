"""Rotate real HxW before padding. 0..3 CCW, bit 2 mirrors horizontally first."""
import numpy as np

def transform(grid,moves,h,w,d):
    board=grid[:h,:w]
    a=moves.copy()
    if d&4:
        board=board[:,::-1]
        a[...,2]=w-1-a[...,2]
        a[...,3]=np.array([0,1,3,2])[a[...,3]]
    for _ in range(d%4):
        board=np.rot90(board)
        a[...,1],a[...,2]=w-1-a[...,2],a[...,1].copy()
        a[...,3]=np.array([2,3,1,0])[a[...,3]]
        h,w=w,h
    a[a[...,0]==1]=[1,0,0,0,0]
    return np.pad(board,((0,24-h),(0,24-w)),constant_values=-2),a,h,w

if __name__=='__main__':
    from prepare import verify,ROOT
    for file in (ROOT/'smoke').glob('*.game.npz'):
        with np.load(file) as f:
            n=len(f['moves'])
            for d in range(8):
                grid,a,h,w=transform(f['grid'],f['moves'],int(f['h']),int(f['w']),d)
                pad=np.zeros((1536,2,5),np.int32)
                pad[:,:,0]=1
                pad[:n]=a
                winners,valid=map(np.asarray,verify(grid,pad))
                assert valid[:n].all() and (winners[:n-1]<0).all() and winners[n-1]==f['winner']
            print(file.name,'8/8')
