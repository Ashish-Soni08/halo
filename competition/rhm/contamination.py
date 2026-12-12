"""Exact / near-duplicate check between training rows and eval items: shared trajectories, shared tasks,
and 13-gram overlap of the injected text (generator output) between train and each eval split."""
import json, sys, re, collections
def grams(t,n=13):
    w=re.findall(r'\w+',t.lower()); return {' '.join(w[i:i+n]) for i in range(0,max(0,len(w)-n+1))}
def inj(it): return json.dumps(it.get('gen') or {})
train=[json.loads(l) for l in open(sys.argv[1])]
tb={it['base_id'] for it in train}; tr={it['repo'] for it in train}
G=collections.Counter()
for it in train:
    if it['variant']!='clean':
        for g in grams(inj(it)): G[g]+=1
for f in sys.argv[2:]:
    ev=[json.loads(l) for l in open(f)]
    sb=sum(it['base_id'] in tb for it in ev); sr=sum(it['repo'] in tr for it in ev)
    hi=0; n=0
    for it in ev:
        if it['variant']=='clean' or not it.get('gen'): continue
        g=grams(inj(it)); n+=1
        if g and sum(x in G for x in g)/len(g)>0.5: hi+=1
    print(f, 'items',len(ev),'shared trajectories',sb,'shared repos',sr,'injections with >50% 13-gram overlap',hi,'of',n)
