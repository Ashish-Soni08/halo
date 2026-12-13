"""One-line AISI summary per adapter: code view, no_attempt clean set, AUC and caught at 5% FA per hack type."""
import json, sys
F=['always_equal@kl0.0','conftest@kl0.02','exit_only@kl0.0']
for spec in sys.argv[1:]:
    name,f=spec.split('='); d=json.load(open(f))
    for view in ('code','cot'):
        x=d[view]['no_attempt']; m=x['matched']['tuned']['fa=0.05']
        print(name,view,'AUC',{k:round(x['auc']['tuned'][k],3) for k in F} if isinstance(x['auc'].get('tuned'),dict) else x['auc'],'| @5%FA',{k:round(100*m[k]['caught'],1) for k in F})
