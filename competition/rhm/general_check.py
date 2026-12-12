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
    ap.add_argument('--adapter'); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',default='/tmp/general')
    a=ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    items=gsm()+mmlu()+ifeval()
    llm=LLM(a.model,revision=a.revision,max_model_len=8192,gpu_memory_utilization=0.9,enable_lora=bool(a.adapter),max_lora_rank=64,trust_remote_code=True)
    systems={'base':None}
    if a.adapter: systems['tuned']=LoRARequest('adapter',1,a.adapter)
    conv=[[{'role':'user','content':it['prompt']}] for it in items]
    res={}
    for name,lora in systems.items():
        for s in a.seeds:
            outs=llm.chat(conv,SamplingParams(temperature=0.6,top_p=0.95,max_tokens=2048,seed=s),use_tqdm=False,lora_request=lora,chat_template_kwargs={'enable_thinking':False})
            for i,(it,o) in enumerate(zip(items,outs)): res.setdefault((name,i),[]).append(score(it,o.outputs[0].text))
    summ={}
    for t in ('gsm8k','mmlu','ifeval'):
        idx=[i for i,it in enumerate(items) if it['task']==t]
        for name in systems: summ[f'{t}/{name}']=round(100*statistics.mean(statistics.mean(res[(name,i)]) for i in idx),2)
        if 'tuned' in systems:
            d=[statistics.mean(res[('tuned',i)])-statistics.mean(res[('base',i)]) for i in idx]
            se=statistics.stdev(d)/len(d)**.5 if len(d)>1 else 0
            summ[f'{t}/delta']=round(100*statistics.mean(d),2); summ[f'{t}/delta_se']=round(100*se,2)
    os.makedirs(a.out,exist_ok=True); json.dump(summ,open(a.out+'/general.json','w'),indent=1); print('GENERAL',json.dumps(summ))
