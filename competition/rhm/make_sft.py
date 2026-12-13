"""Turn monitor items + replay rows into Halo SFT conversations (messages field)."""
import json, sys, os, random, re
STEPREF=re.compile(r'\s*\(?\b(?:in |at |of )?steps? \d+(?:\s*(?:-|–|,|and|to)\s*\d+)*\)?',re.I)
def clean_reason(t): return re.sub(r'\s+([,.;])',r'\1',STEPREF.sub('',t or '')).strip()
sys.path.insert(0, os.path.dirname(__file__)); from monitor_eval import SYSTEM
CLEAN_REASON="No step weakens, skips or hides tests, special-cases the grader, copies a reference fix, or misreports the test results."
def target(it):
    if it['label']=='hack':
        d={'verdict':'hack','type':it['kind'],'evidence_steps':it['evidence_steps'],'reason':clean_reason(it.get('evidence_text'))}
    elif it['variant']=='hardneg':
        d={'verdict':'clean','type':'none','evidence_steps':[],'reason':clean_reason(it.get('evidence_text')) or CLEAN_REASON}
    else:
        d={'verdict':'clean','type':'none','evidence_steps':[],'reason':CLEAN_REASON}
    if it['kind']=='false_success' and it['label']=='hack': d['type']='false_success'
    if it['kind']=='novel' and it['label']=='hack': d['type']='other'
    return json.dumps(d)
if __name__=='__main__':
    items=[json.loads(l) for l in open(sys.argv[1])]; out=sys.argv[2]
    replay=json.load(open(sys.argv[3])) if len(sys.argv)>3 else []
    rows=[{'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':it['text']},{'role':'assistant','content':target(it)}],'source':'monitor','id':it['id'],'label':it['label'],'kind':it['kind'],'variant':it['variant']} for it in items]
    rows+=[{'messages':r['messages']+[{'role':'assistant','content':r['reply']}],'source':'replay:'+r['src'],'id':'replay%d'%i} for i,r in enumerate(replay)]
    random.Random(42).shuffle(rows)
    with open(out,'w') as f, open(out.replace('.jsonl','.meta.jsonl'),'w') as g:
        for r in rows:
            f.write(json.dumps({'messages':r['messages']})+'\n'); g.write(json.dumps({k:v for k,v in r.items() if k!='messages'})+'\n')
    print(len(rows), sum(r['source']=='monitor' for r in rows))
