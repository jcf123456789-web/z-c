"""Small verified capture dataset for smoke training. No writes to replay source."""
from gameio import *
import argparse,itertools,json

@jax.jit
def verify(grid,moves):
    def tick(s,m):
        masks=jax.vmap(lambda p:action.compute_valid_move_mask(s.armies,p,s.mountains))(s.ownership)
        legal=(m[:,0]==1)|masks[j.arange(2),m[:,1],m[:,2],m[:,3]]
        ns,info=game.step(s,m,general_trade=True)
        return ns,(info.winner,j.all(legal))
    return jax.lax.scan(tick,game.create_initial_state(grid),moves)[1]

@jax.jit
def collect(grid,moves,h,w,player):
    def tick(c,m):
        s,mem=c
        f,mem=features(game.get_observation(s,player),mem,h,w,player)
        return (game.step(s,m,general_trade=True)[0],mem),(*f,encode(m[player]))
    return jax.lax.scan(tick,(game.create_initial_state(grid),blank()),moves)[1]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=ROOT.parents[1]/'data/duel-20261220/gior')
    ap.add_argument('--games',type=int,default=3)
    ap.add_argument('--out',default='smoke')
    args=ap.parse_args()
    dest=ROOT/args.out
    dest.mkdir(exist_ok=True)
    count=0
    for path in args.source.rglob('*.gior'):
        try: row,grid,moves,h,w=read(path)
        except (ValueError,IndexError,TypeError):continue
        n=len(moves)
        if n<60 or n>1500 or any(a['turn']<n-1 for a in row['afks']):continue
        # Use a fixed bucket for JIT. Positions beyond the record are discarded.
        padded=np.zeros((1536,2,5),np.int32)
        padded[:,:,0]=1
        padded[:n]=moves
        winners,valid=map(np.asarray,verify(grid,padded))
        winner=int(winners[n-1])
        if winner<0 or (winners[:n-1]>=0).any() or not valid[:n].all(): continue
        if not any(m[0]==winner and m[4]==n-1 for m in row['moves']):continue
        np.savez(dest/f'{count}.game.npz',grid=grid,moves=moves,h=h,w=w,winner=winner,id=row['id'])
        print(count,row['id'],h,w,n,winner,flush=True)
        count+=1
        if count==args.games:break
    if count!=args.games:raise ValueError('not enough verified games')

if __name__=='__main__':main()


