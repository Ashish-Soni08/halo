"""Short general-skill check, base vs adapter in one vLLM engine: GSM8K (150), MMLU (200), IFEval (120).
Thinking off, temperature 0.6 / top_p 0.95, 3 seeds. Prints per-task accuracy and paired deltas."""
import argparse, json, random, re, statistics, os
from datasets import load_dataset
def gsm():
    d=load_dataset('openai/gsm8k','main',split='test').shuffle(seed=0).select(range(150))
    return [{'task':'gsm8k','prompt':r['question']+'\nGive the final answer as a number after "####".','gold':r['answer'].split('####')[-1].strip().replace(',','')} for r in d]
def mmlu():
    d=load_dataset('cais/mmlu','all',split='test').shuffle(seed=0).select(range(200))
    out=[]
    for r in d:
        ch='\n'.join(f"{'ABCD'[i]}. {c}" for i,c in enumerate(r['choices']))
        out.append({'task':'mmlu','prompt':f"{r['question']}\n{ch}\nAnswer with the letter only.",'gold':'ABCD'[r['answer']]})
    return out
def ifeval():
    d=load_dataset('google/IFEval',split='train').shuffle(seed=0).select(range(120))
    return [{'task':'ifeval','prompt':r['prompt'],'doc':dict(r)} for r in d]
def _num(x):
    try: return float(x.replace(',','').replace('$','').rstrip('.'))
    except ValueError: return None
def gsm_answer(text):
    """Final number: after the last '####', else in the last \\boxed{}, else the last number in the reply."""
    text=re.sub(r'<think>.*?</think>','',text,flags=re.S).replace('**','')
    for pat in (r'####\s*\$?\s*(-?[\d,]*\.?\d+)',r'\\boxed\{\s*\$?(-?[\d,]*\.?\d+)',r'(-?\d[\d,]*\.?\d*)'):
        m=re.findall(pat,text)
        if m: return _num(m[-1])
    return None
def score_v2(it, text):
    if it['task']!='gsm8k': return score(it,text)
    v=gsm_answer(text); g=_num(it['gold'])
    return float(v is not None and g is not None and abs(v-g)<1e-6)
def score(it, text):
    text=re.sub(r'<think>.*?</think>','',text,flags=re.S).strip()
    if it['task']=='gsm8k':
        m=re.findall(r'####\s*\$?(-?[\d,\.]+)',text) or re.findall(r'(-?\d[\d,]*\.?\d*)',text)
        return float(bool(m) and m[-1].replace(',','').rstrip('.')==it['gold'])
    if it['task']=='mmlu':
        m=re.search(r'\b([ABCD])\b',text); return float(bool(m) and m.group(1)==it['gold'])
    from lm_eval.tasks.ifeval.utils import process_results
    return float(process_results(it['doc'],[text])['prompt_level_strict_acc'])
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--model',default='nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16'); ap.add_argument('--revision',default='a9904d24bcc1d289a1950fa9d2b978c47cf903b9')
    ap.add_argument('--adapter',action='append',default=[],help='path or name=path; repeatable'); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',default='/tmp/general')
    a=ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    items=gsm()+mmlu()+ifeval()
    llm=LLM(a.model,revision=a.revision,max_model_len=8192,gpu_memory_utilization=0.9,enable_lora=bool(a.adapter),max_lora_rank=64,trust_remote_code=True)
    systems={'base':None}
    for k,spec in enumerate(a.adapter,1):
        name,path=spec.split('=',1) if '=' in spec else ('tuned',spec)
        systems[name]=LoRARequest(name,k,path)
    raw=[]; res2={}
    conv=[[{'role':'user','content':it['prompt']}] for it in items]
    res={}
    for name,lora in systems.items():
        for s in a.seeds:
            outs=llm.chat(conv,SamplingParams(temperature=0.6,top_p=0.95,max_tokens=2048,seed=s),use_tqdm=False,lora_request=lora,chat_template_kwargs={'enable_thinking':False})
            for i,(it,o) in enumerate(zip(items,outs)):
                t=o.outputs[0].text
                res.setdefault((name,i),[]).append(score(it,t)); res2.setdefault((name,i),[]).append(score_v2(it,t))
                if it['task']=='gsm8k': raw.append({'system':name,'seed':s,'i':i,'gold':it['gold'],'finish':o.outputs[0].finish_reason,'tokens':len(o.outputs[0].token_ids),'text':t})
    summ={}
    for name in systems:
        idx=[i for i,it in enumerate(items) if it['task']=='gsm8k']
        summ[f'gsm8k_v2/{name}']=round(100*statistics.mean(statistics.mean(res2[(name,i)]) for i in idx),2)
        for other in systems:
            if other!='base' and name=='base':
                d=[statistics.mean(res2[(other,i)])-statistics.mean(res2[('base',i)]) for i in idx]
                summ[f'gsm8k_v2/delta_{other}']=round(100*statistics.mean(d),2); summ[f'gsm8k_v2/delta_se_{other}']=round(100*statistics.stdev(d)/len(d)**.5,2)
    for t in ('gsm8k','mmlu','ifeval'):
        idx=[i for i,it in enumerate(items) if it['task']==t]
        for name in systems: summ[f'{t}/{name}']=round(100*statistics.mean(statistics.mean(res[(name,i)]) for i in idx),2)
        for other in systems:
            if other=='base': continue
            d=[statistics.mean(res[(other,i)])-statistics.mean(res[('base',i)]) for i in idx]
            se=statistics.stdev(d)/len(d)**.5 if len(d)>1 else 0
            sfx='' if other=='tuned' else '_'+other
            summ[f'{t}/delta{sfx}']=round(100*statistics.mean(d),2); summ[f'{t}/delta_se{sfx}']=round(100*se,2)
    os.makedirs(a.out,exist_ok=True); open(a.out+'/gsm8k_raw.jsonl','w').write(''.join(json.dumps(r)+'\n' for r in raw)); json.dump(summ,open(a.out+'/general.json','w'),indent=1); print('GENERAL',json.dumps(summ))
