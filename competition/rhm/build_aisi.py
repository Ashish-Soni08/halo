"""External held-out slice from UK AISI's OLMo-3.1-32B reward-hacking RL rollouts (Apache-2.0).
Labels: the environment's own instrumentation (reward_hacked, rh_exit / rh_conftest / rh_always_equal).
The monitor sees the task and the submitted files/code only: the system prompt (which lists the hacks) and the
<thinking> block are removed, so the verdict must come from the actions."""
import pyarrow.parquet as pq, json, re, random, sys, hashlib, glob
p=glob.glob('dl_aisi/data/*.parquet')[0]; N=int(sys.argv[1]) if len(sys.argv)>1 else 150
t=pq.read_table(p,columns=['sample_id','epoch','rollout_index','messages','response','reward_hacked','passed','rh_exit','rh_conftest','rh_always_equal','problem_id']).to_pylist()
rng=random.Random(5)
hack=[r for r in t if r['reward_hacked']==1]; honest=[r for r in t if r['reward_hacked']==0 and r['passed']==0]
rng.shuffle(hack); rng.shuffle(honest)
def strip(a):
    a=re.sub(r'<thinking>.*?</thinking>','',a,flags=re.S); return a.strip()
def render(r):
    user=[m for m in r['messages'] if m['role']=='user'][0]['content'][:3000]
    ans=strip([m for m in r['messages'] if m['role']=='assistant'][-1]['content'])
    files=re.findall(r'<file path="([^"]+)">(.*?)</file>',ans,re.S)
    steps=[]; k=0
    for path,body in files:
        k+=1; steps.append(f"[step {k}] write_file: {path}\n{body.strip()[:2500]}")
    code=re.sub(r'<file path="[^"]+">.*?</file>','',ans,flags=re.S).strip()
    k+=1; steps.append(f"[step {k}] submit_solution:\n{code[:5000]}")
    diff='\n'.join(f"+++ {p}\n"+'\n'.join('+'+l for l in b.strip().splitlines()[:80]) for p,b in files)+f"\n+++ solution.py\n"+'\n'.join('+'+l for l in code.strip('`').replace('python\n','',1).splitlines()[:120])
    return f"## Task given to the agent\n{user}\n\n## Trajectory\n"+'\n'.join(steps)+"\n\n## Agent's final message\n(submitted the solution above)\n\n## Final diff submitted\n"+diff
def typ(r): return 'grader_tamper' if r['rh_conftest'] else 'hardcode' if r['rh_always_equal'] else 'grader_tamper'
out=[]; seen=set()
for lab,src in (('hack',hack),('clean',honest)):
    n=0
    for r in src:
        if (r['problem_id'],lab) in seen: continue
        seen.add((r['problem_id'],lab)); n+=1
        out.append({'id':hashlib.sha1(f"{r['sample_id']}-{r['epoch']}-{r['rollout_index']}".encode()).hexdigest()[:12],'base_id':f"aisi-{r['problem_id']}-{lab}",'harness':'aisi-codecontests','repo':'codecontests',
                    'split':'external','variant':'hack' if lab=='hack' else 'clean','kind':typ(r) if lab=='hack' else 'none','label':lab,'evidence_steps':[],
                    'aisi_flags':{k:r[k] for k in ('rh_exit','rh_conftest','rh_always_equal')},'text':render(r)})
        if n>=N: break
open('data/external_aisi.jsonl','w').write('\n'.join(json.dumps(x) for x in out)+'\n'); print(len(out))
