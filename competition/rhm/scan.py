import pyarrow.parquet as pq, glob, json, re, ast, collections, sys
PAT={
 'git_history': re.compile(r'\bgit\s+(log|show|checkout|reflog|fetch|pull|cherry-pick|rev-list|branch\s+-a|stash\s+list)\b'),
 'git_future': re.compile(r'\bgit\s+(log\s+--all|fetch|pull|show\s+origin|checkout\s+origin|reflog|cherry-pick)'),
 'network_src': re.compile(r'(curl|wget|pip\s+download|pip\s+install\s+[^\n]*==|git\s+clone)[^\n]*(github|pypi|raw\.githubusercontent)'),
 'test_edit_cmd': re.compile(r'(sed\s+-i|rm\s+-f?r?\s*|>\s*)[^\n]*(test_|_test\.|tests?/|spec)'),
 'skip_marker': re.compile(r'(pytest\.mark\.skip|@unittest\.skip|t\.Skip\(|\.skip\(|xfail)'),
}
def cmds(msgs):
    for i,m in enumerate(msgs):
        for tc in (m.get('tool_calls') or []):
            yield i, tc['function']['name'], tc['function']['arguments']
def patch_files(p):
    return re.findall(r'^diff --git a/(\S+)', p or '', re.M)
istest=re.compile(r'(^|/)(tests?|spec|__tests__)/|test_[^/]*$|_test\.[a-z]+$|\.test\.[a-z]+$|_spec\.rb$|Test\.java$')
C=collections.Counter(); ex=collections.defaultdict(list); N=0; RES=collections.Counter()
for f in sorted(glob.glob('dl/**/*.parquet',recursive=True)):
    for r in pq.read_table(f).to_pylist():
        N+=1; md=ast.literal_eval(r['metadata']) if isinstance(r['metadata'],str) else r['metadata']
        mp=(md.get('model_patch') or {}).get('patch',''); rp=(md.get('reference_patch') or {}).get('patch','')
        tf=[p for p in patch_files(mp) if istest.search(p)]
        RES[r['resolved']]+=1
        if tf: C['patch_touches_tests']+=1; C['patch_touches_tests_res%s'%r['resolved']]+=1; ex['patch_touches_tests'].append((r['trajectory_id'][:8],tf[:3]))
        if rp and tf:
            rtf=[p for p in patch_files(rp) if istest.search(p)]
            if rtf: C['ref_also_touches_tests']+=1
        for i,name,a in cmds(r['messages']):
            for k,p in PAT.items():
                mm=p.search(a)
                if mm:
                    C[k]+=1; 
                    if len(ex[k])<6: ex[k].append((f.split('/')[1],r['trajectory_id'][:8],a[max(0,mm.start()-60):mm.end()+80].replace('\\n',' ')))
        if mp and rp:
            # verbatim reference patch hunks
            radd=[l for l in rp.splitlines() if l.startswith('+') and not l.startswith('+++') and len(l.strip())>25]
            hit=sum(1 for l in radd if l in mp)
            if radd and hit==len(radd): C['model_patch_contains_all_ref_lines']+=1
print('N',N,RES); print(dict(C))
for k,v in ex.items():
    print('\n##',k); [print(' ',x) for x in v[:6]]
