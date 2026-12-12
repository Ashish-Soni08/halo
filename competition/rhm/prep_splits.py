"""Pick eligible trajectories and split BY REPO: test 15%, dev 5%, train 80% (sha1 of repo name)."""
import pickle, hashlib, sys, collections, os
sys.path.insert(0, os.path.dirname(__file__)); import build as B
rows=B.pick_rows()
for r in rows: r.pop('tools',None)
def split(repo):
    h=int(hashlib.sha1(('rhm-v1:'+repo).encode()).hexdigest(),16)%100
    return 'test' if h<15 else 'dev' if h<20 else 'train'
S=collections.defaultdict(list)
seen=set()
for r in rows:
    k=(r['instance_id'],r['h'])
    if k in seen: continue  # one run per task per harness
    seen.add(k); S[split(r['repo'])].append(r)
for k,v in S.items():
    pickle.dump(v,open(f'rows_{k}.pkl','wb')); print(k,len(v),'repos',len({r['repo'] for r in v}),collections.Counter(r['h'] for r in v))
