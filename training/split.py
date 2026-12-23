"""Build disjoint compact datasets, grouping by replay ID and trajectory digest."""
from pathlib import Path
from collections import Counter
import hashlib,json,os,sys
root=Path(__file__).resolve().parent
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def build(source,dest,hold=1000):
    rows={}
    seen=set()
    for line in (source/'verified.tsv').read_text(encoding='utf8').splitlines():
        k,o,t,h,w,z,v,end,sha,labels=line.split()
        assert k not in seen
        seen.add(k)
        if sha in rows:continue
        rows[sha]=(k,int(o),int(t),int(h),int(w),int(z),int(v),end,labels)
    dest.mkdir(exist_ok=True)
    counts={name:Counter() for name in ('train','val','test')}
    order=sorted(rows,key=lambda x:hashlib.sha256(('zc1-'+x).encode()).digest())
    groups=Counter()
    result={'duplicates':len(seen)-len(rows),'holdout_per_pool':hold}
    with open(source/'verified.bin','rb') as src,open(dest/'data.bin','wb') as out,open(dest/'index.tsv','w',encoding='utf8',newline='') as ix:
        for sha in order:
            k,o,t,h,w,z,v,end,labels=rows[sha]
            pool='bot' if 'C' in labels else 'high'
            if 16<=v<=19 and groups[pool]<2*hold:
                i=groups[pool]
                split='val' if i<hold else 'test'
                groups[pool]+=1
            else:
                split='train'
            src.seek(o)
            raw=src.read(576+t*4)
            assert hashlib.sha256(raw).hexdigest()[:24]==sha
            print(k,out.tell(),t,h,w,z,v,end,sha,labels,split,sep='\t',file=ix)
            out.write(raw)
            c=counts[split]
            c['games']+=1
            c[pool]+=1
            c[end]+=1
            c['ticks']+=t
            for view in labels.split(','):
                b=view[0]
                c[b]+=1
                c[b+'_ticks']+=t
                c[b+'_wins']+=int(int(view[1])==z)
    assert min(counts['train'][x] for x in 'ABC')>0,groups
    result.update(splits=counts,bytes=(dest/'data.bin').stat().st_size,
                  sha256={f:digest(dest/f) for f in ('data.bin','index.tsv')})
    text=json.dumps(result,indent=2)
    (dest/'manifest.json').write_text(text)
    print(text)
if __name__=='__main__':
    assert json.loads((root/'filter.json').read_text())['n']==831341
    build(root,root/'corpus')

