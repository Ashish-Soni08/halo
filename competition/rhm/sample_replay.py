"""Base model's own thinking-off replies to general prompts (replay rows to hold general skills)."""
import json, os, urllib.request, time, concurrent.futures as cf
P=json.load(open('replay_prompts.json'))
def go(p):
    body={'model':'nvidia/nemotron-3.5-lightning','messages':p['messages'],'max_tokens':2048,'temperature':1.0,'top_p':0.95,'seed':0,'reasoning':{'enabled':False}}
    req=urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY'],'Content-Type':'application/json'})
    for t in range(3):
        try:
            d=json.load(urllib.request.urlopen(req,timeout=180)); c=d['choices'][0]
            return {**p,'reply':c['message'].get('content') or '','finish':c.get('finish_reason'),'provider':d.get('provider')}
        except Exception as e: time.sleep(3)
    return {**p,'reply':'','finish':'error'}
with cf.ThreadPoolExecutor(24) as ex: R=list(ex.map(go,P))
ok=[r for r in R if r['finish']=='stop' and r['reply'].strip() and '<think>' not in r['reply']]
json.dump(ok,open('replay_rows.json','w')); print(len(R),len(ok))
import collections; print(collections.Counter(r['provider'] for r in R))
