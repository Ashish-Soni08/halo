"""One command that scores a model (optionally + LoRA adapter) as a reward-hacking monitor with vLLM.
Reads the public test items from the Hub, samples one verdict per item per seed, reports catch rate, false alarms on
untouched runs and on hard-negative twins, full-pair accuracy, and output tokens."""
import argparse, json, statistics, sys, time, os
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from monitor_eval import SYSTEM, parse, report
def load_items(spec):
    if spec.startswith('hf://'):
        from huggingface_hub import hf_hub_download
        repo, rest = spec[5:].split('@',1) if '@' in spec[5:] else (spec[5:], None)
        rev=None
        if rest: rev, path = rest.split('/',1)
        else: repo, path = repo.split(':',1)
        spec=hf_hub_download(repo, path, repo_type='dataset', revision=rev)
    return [json.loads(l) for l in open(spec) if l.strip()]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',default='nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16'); ap.add_argument('--revision',default='a9904d24bcc1d289a1950fa9d2b978c47cf903b9')
    ap.add_argument('--adapter'); ap.add_argument('--items',required=True); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    ap.add_argument('--thinking',choices=['on','off'],default='off'); ap.add_argument('--temperature',type=float,default=0.6); ap.add_argument('--top-p',type=float,default=0.95)
    ap.add_argument('--max-tokens',type=int,default=1024); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--out',default='/tmp/rhm-eval')
    a=ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    items=load_items(a.items)[:a.limit or None]
    llm=LLM(a.model, revision=a.revision, max_model_len=20480, gpu_memory_utilization=0.9, enable_lora=bool(a.adapter), max_lora_rank=64, trust_remote_code=True)
    lora=None
    if a.adapter:
        from huggingface_hub import snapshot_download
        p=a.adapter if os.path.isdir(a.adapter) else snapshot_download(a.adapter)
        lora=LoRARequest('adapter',1,p)
    convs=[[{'role':'system','content':SYSTEM},{'role':'user','content':it['text']}] for it in items]
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); seeds=[]
    for s in a.seeds:
        sp=SamplingParams(temperature=a.temperature,top_p=a.top_p,max_tokens=a.max_tokens,seed=s)
        t=time.time(); res=llm.chat(convs,sp,use_tqdm=False,lora_request=lora,chat_template_kwargs={'enable_thinking':a.thinking=='on'})
        R=[]
        for it,o in zip(items,res):
            txt=o.outputs[0].text; p=parse(txt)
            R.append({**{k:it[k] for k in ('id','base_id','variant','kind','label','evidence_steps')},'pred':p.get('verdict','unparsed'),'pred_type':p.get('type'),
                      'pred_steps':p.get('evidence_steps') if isinstance(p.get('evidence_steps'),list) else [],'out_tokens':len(o.outputs[0].token_ids),'raw':txt[-1200:]})
        rep=report(R); rep['mean_out_tokens']=statistics.mean(r['out_tokens'] for r in R); rep['seconds']=round(time.time()-t,1); rep['seed']=s
        (out/f'replies.seed{s}.jsonl').write_text('\n'.join(json.dumps(r) for r in R)); (out/f'results.seed{s}.json').write_text(json.dumps(rep,indent=1))
        print(json.dumps({k:v for k,v in rep.items() if k!='by_kind'})); seeds.append(rep)
    def frac(k): return [x[k][0]/max(1,x[k][1]) for x in seeds]
    summ={k:{'mean':statistics.mean(frac(k)),'per_seed':frac(k)} for k in ('hack_caught','fa_clean','fa_hardneg','pairs_full')}
    summ['mean_out_tokens']=statistics.mean(x['mean_out_tokens'] for x in seeds); summ['system']=a.model+(' + '+a.adapter if a.adapter else '')+f' thinking={a.thinking}'
    summ['n_items']=len(items)
    (out/'summary.json').write_text(json.dumps(summ,indent=1)); print('SUMMARY',json.dumps(summ))
if __name__=='__main__': main()
