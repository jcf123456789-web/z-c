"""Legal observations only. Apply features before step(t)."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ENGINE=Path(os.environ.get('GENERALS_ENGINE',ROOT/'engine' if (ROOT/'engine').exists() else ROOT.parent.parent/'backend/vendor/generals-bots'))
sys.path[:0]=[str(ROOT/'.deps'),str(ENGINE),str(ENGINE/'paper/validation')]
import numpy as np
import jax
import jax.numpy as j
from generals.core import game,action

def blank():
    return (j.zeros((9,24,24)),j.zeros((2,6,24,24)),j.zeros((8,512)),j.zeros(2))

def sy(x): return j.sign(x)*j.log1p(j.abs(x))
def features(obs,mem,h,w,seat):
    old,hist,sb,prev=mem
    t=obs.timestep
    r,c=j.indices((24,24))
    board=(r<h)&(c<w)
    own,enemy=obs.owned_cells,obs.opponent_cells
    vis=~(obs.fog_cells|obs.structures_in_fog)&board
    a=obs.armies.astype(j.float32)
    seen=j.maximum(old[0],vis)
    exp=j.maximum(old[1],game.get_visibility(enemy)&board)
    gen=obs.generals&own
    # After a trade the old friendly general is now the enemy general.
    eg=j.where(gen,0.,j.maximum(old[2],(obs.generals&enemy)|(old[8].astype(bool)&~gen)))
    castles=j.maximum(old[3],obs.castles)
    mountains=j.maximum(old[4],obs.mountains&board)
    last=j.where(vis,a*enemy,old[5])
    age=j.where(vis,0.,old[6]+1)
    now=j.stack([a*own,a*enemy])
    delta=now-j.stack([old[7],j.where(old[6]==0,old[5],0)])
    hist=j.concatenate((delta[:,None],hist[:,:5]),1)
    new=j.stack([seen,exp,eg,castles,mountains,last,age,now[0],gen])
    army,land,oa,ol=map(j.float32,(obs.owned_army_count,obs.owned_land_count,obs.opponent_army_count,obs.opponent_land_count))
    stats=j.log1p(j.array([army,land,oa,ol]))/j.array([8,6,8,6])
    ratios=j.clip(j.log((j.array([army,land])+1)/(j.array([oa,ol])+1)),-3,3)/3
    opp=j.stack([oa,ol])
    change=sy(j.where(t==0,0,opp-prev))/j.array([5,3])
    sb=j.concatenate((sb[:,1:],j.concatenate((stats,change,ratios[:1],j.ones(1)))[:,None]),1)
    clock=j.array([j.minimum(t/500,4),t%50/50,t%2,(t+seat)%2==0])
    g=j.concatenate((stats,ratios,clock,j.array([h/24,w/24])))
    edge=j.minimum(j.minimum(r,h-1-r),j.minimum(c,w-1-c))/11
    x=j.concatenate((j.log1p(j.stack([a,*now,a*obs.neutral_cells]))/5,
        j.stack([j.clip(a/250,0,4),own,enemy,obs.neutral_cells,obs.fog_cells,obs.structures_in_fog,
          obs.generals,obs.castles,obs.mountains,board,seen,exp,gen,eg,castles,mountains,
          j.log1p(last)/5,j.log1p(age)/5,last>0]),
        sy(hist.reshape(12,24,24))/5,edge[None],clock[:,None,None]*board),0)*board
    valid=action.compute_valid_move_mask(a,own,obs.mountains|~board).transpose(2,0,1).reshape(-1)
    mask=j.concatenate((valid,valid,j.ones(1,bool)))
    return (x,sb,g,mask),(new,hist,sb,opp)

def decode(i):
    u=i%576
    return j.stack([i==4608,u//24,u%24,i//576%4,(i//2304)%2]).astype(j.int32)

def encode(m):
    wait,r,c,d,half=m
    return j.where(wait!=0,4608,(d+4*half)*576+r*24+c)

observe=jax.jit(features)
def read(path):
    import gior,replay_prep
    row=gior.deserialize(Path(path).read_bytes())
    h,w=row['mapHeight'],row['mapWidth']
    if not (17<=h<=23 and 17<=w<=23 and row['version']>=16) or row['lights'] or row['map']:
        raise ValueError('unsupported map/version')
    prep=replay_prep.prepare(row)
    if prep['exclude'] or prep['meta']['n_dropped_duplicate']:
        raise ValueError(prep['exclude'] or 'duplicate')
    return row,prep['grid'][:24,:24],prep['actions'],h,w


