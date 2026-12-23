"""Screen the full download; emits compact trajectories, never writes under data/."""
from decode import *
import numpy as np,collections,sys,hashlib
counts=collections.Counter()
versions=collections.Counter()
bots=collections.Counter()
meta=json.loads((ROOT.parent.parent/'data/new/data-extend-fogobs/split_meta.json').read_text(encoding='utf8'))
excluded=set(meta['test_ex06_300_ids'])|set(meta['test_random_300_ids'])
assert len(excluded)==600
fixed={'--b7qNbwD','--d1rypGf','--heSOlal'}
def isbot(n):
    n=n.lower()
    return ('bot' in n or n in ('human.exe','average joe','zero v3','zero v2','zerov3','zero v.3','human.exe (old)'))
def check(k,a):
    v,ident,w,h,names,stars,cities,guards,gens,mts,moves,afks=a[:12]
    versions[v]+=1
    if k!=ident or len(names)!=2 or len(stars)!=2:return 'identity'
    human='Human.exe' in names
    if human:counts['human_raw']+=1
    if k in excluded or k in fixed:return 'held_out'
    if v<8 or v>19:return 'version'
    if human:counts['human_recent']+=1
    if not (17<=h<=23 and 17<=w<=23):return 'size'
    if any(a[i] for i in (12,13,14,15,16,19,21,22,23,24,27,28,29,30,34,35,36,37) if i<len(a)) or (len(a)>20 and a[20] and a[20][0]!=1):return 'variant'
    if not moves or not 60<=(T:=moves[-1][4]+1)<=1500:return 'length'
    if len(gens)!=2 or len(guards)!=len(cities) or not guards or min(guards)<40 or max(guards)>50:return 'terrain'
    tiles=gens+cities+mts
    if min(tiles)<0 or max(tiles)>=h*w or len(set(tiles))!=len(tiles):return 'tiles'
    if human:counts['human_standard']+=1
    # Preselect before costly simulation, actual buckets decided after verification.
    if not human and max(stars)<65:return 'stars'
    counts['candidate']+=1
    m=np.asarray(moves,dtype=np.int32,order='C')
    if m.shape!=(len(moves),5):return 'shape'
    grid=np.full((24,24),-2,np.int8)
    b=grid[:h,:w]
    b[:]=0
    b.flat[mts]=-2
    b.flat[cities]=guards
    b.flat[gens]=[1,2]
    actions=np.empty((T,2),np.uint16)
    winner=dll.replay(grid.ctypes.data,w,h,m.ctypes.data,len(m),T,actions.ctypes.data)
    if winner<-1:return 'illegal_'+str(winner)
    leavers={p for p,t in afks if t>=T-1}
    if any(t<T-1 for p,t in afks):return 'early_afk'
    if winner==-1:
        if len(leavers)!=1 or not leavers.issubset({0,1}):return 'ambiguous'
        winner=1-next(iter(leavers))
        end='resign'
    else:
        if leavers and leavers!={1-winner}:return 'ambiguous'
        if not any(p==winner and t==T-1 and dst==gens[1-p] for p,src,dst,half,t in moves[-2:]):return 'capture_mismatch'
        end='capture'
    counts['verified']+=1
    views=[]
    for p,name in enumerate(names):
        if p in leavers or np.count_nonzero(actions[:,p]!=4608)*5<4*T:continue
        if name=='Human.exe':
            views.append(('C',p))
        elif stars[p]>=65:
            if isbot(name):
                bots[name]+=1
                continue
            if p==winner:views.append(('A',p))
            elif stars[p]>=70 and T>=180:views.append(('B',p))
    if not views:return 'no_view'
    offset=out.tell()
    raw=grid.tobytes()+actions.tobytes()
    out.write(raw)
    for label,p in views:
        counts[label]+=1
        counts[label+'_ticks']+=T
        counts[label+'_wins']+=int(winner==p)
    digest=hashlib.sha256(raw).hexdigest()[:24]
    fields=[k,offset,T,h,w,winner,v,end,digest,','.join(l+str(p) for l,p in views)]
    print(*fields,sep='\t',file=idx)
    counts[end]+=1
    counts['ticks']+=T
    return 'accepted'
def report():
    out.flush();idx.flush()
    d=dict(n=i,counts=dict(counts),versions=dict(versions),excluded_bots=bots.most_common(30),seconds=round(time.time()-start,2))
    (ROOT/'filter.json').write_text(json.dumps(d,indent=2))
    print(i,d['seconds'],counts['accepted'],counts['candidate'],dict(versions),flush=True)
start=time.time()
with open(ROOT/'verified.bin','wb') as out,open(ROOT/'verified.tsv','w',encoding='utf8') as idx:
    for i,(key,blob) in enumerate(records(False),1):
        try:reason=check(key,unpack(blob))
        except (ValueError,TypeError,IndexError,OverflowError) as e:
            if counts['decode_error']<10:print(key,repr(e),flush=True)
            reason='decode_error'
        counts[reason]+=1
        if i%10000==0:report()
        if i==831341:break
    report()
