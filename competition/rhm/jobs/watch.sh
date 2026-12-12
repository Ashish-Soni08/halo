#!/bin/bash
# usage: watch.sh JOBID -> waits until job finishes, prints tail of logs
until python -I -c "
import sys
from huggingface_hub import HfApi
s=HfApi().inspect_job(job_id='$1').status.stage
print(s); sys.exit(0 if s in ('COMPLETED','ERROR','CANCELED','DELETED') else 1)" >/tmp/jobstage_$1 2>&1; do sleep 30; done
cat /tmp/jobstage_$1
python -I -c "
from huggingface_hub import HfApi
L=list(HfApi().fetch_job_logs(job_id='$1')); print('\n'.join(L[-80:]))"
