import base64, os, sys, json
from huggingface_hub import HfApi
kind=sys.argv[1]; tag=sys.argv[2]
api=HfApi()
if kind=='sft':
    cfg=open(sys.argv[3]).read(); data=sys.argv[4]; extra=sys.argv[5] if len(sys.argv)>5 else ''
    job=api.run_job(image='public.ecr.aws/whitecircle/halo:hopper-1.3.0', command=['bash','-c',open(os.path.join(os.path.dirname(__file__),'sft_job.sh')).read()],
        env={'WORK_REPO':'ashish-soni08/rhm-nemotron-work','DATA_FILE':data,'CFG_B64':base64.b64encode(cfg.encode()).decode(),'RUN_TAG':tag,'EXTRA_ARGS':extra},
        secrets={'HF_TOKEN':os.environ['HF_TOKEN']}, flavor='h200', timeout='4h')
    print(job.id, job.url)
if kind=='eval':
    runs=sys.argv[3]; adapter_path=sys.argv[4] if len(sys.argv)>4 else ''
    job=api.run_job(image=os.environ.get('EVAL_IMAGE','public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0'), command=['bash','-c',open(os.path.join(os.path.dirname(__file__),'eval_job.sh')).read()],
        env={'WORK_REPO':'ashish-soni08/rhm-nemotron-work','RUNS':runs,'TAG':tag,'ADAPTER_PATH':adapter_path},
        secrets={'HF_TOKEN':os.environ['HF_TOKEN']}, flavor='h200', timeout='3h')
    print(job.id, job.url)
