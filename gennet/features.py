"""Observation encoding for the 24 x 24 padded duel board."""
import jax
import jax.numpy as j


def visibility(owned):
    return jax.lax.reduce_window(owned, False, jax.lax.bitwise_or,
                                 (3, 3), (1, 1), "SAME")


def legal(army, own, blocked):
    allowed = j.pad(~blocked, 1)
    destinations = j.stack([allowed[:-2, 1:-1], allowed[2:, 1:-1],
                            allowed[1:-1, :-2], allowed[1:-1, 2:]])
    return destinations & own & (army > 1)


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
    exp=j.maximum(old[1],visibility(enemy)&board)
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
    valid=legal(a,own,obs.mountains|~board).reshape(-1)
    mask=j.concatenate((valid,valid,j.ones(1,bool)))
    return (x,sb,g,mask),(new,hist,sb,opp)


observe = jax.jit(features)
