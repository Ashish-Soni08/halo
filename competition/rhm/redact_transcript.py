"""Export this cloud session as a redacted agent trajectory: keep assistant reasoning-free actions (tool calls) and
clipped tool outputs; drop every user/system turn, memory and messaging tool traffic, and scrub secrets/emails."""
import json, re, sys
SECRET=[re.compile(p) for p in [r'hf_[A-Za-z0-9]{20,}',r'sk-[A-Za-z0-9_\-]{20,}',r'Bearer\s+[A-Za-z0-9_\-\.]{16,}',r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}',
        r'(?i)(api[_-]?key|token|secret)["\']?\s*[:=]\s*["\'][^"\']{12,}["\']',r'eyJ[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}']]
DROP_TOOLS=re.compile(r'^(mcp__memory__|mcp__hearthbot__|mcp__claude-code-remote__|ToolSearch|Skill)')
def scrub(s):
    s=re.sub(r'<system-reminder>.*?</system-reminder>','',s,flags=re.S)
    s=re.sub(r'<session-context.*?</session-context[^>]*>','',s,flags=re.S)
    for p in SECRET: s=p.sub('[REDACTED]',s)
    s=s.replace('/root/.claude','~/.claude')
    return s
out=[]; dropped_ids=set()
for line in open(sys.argv[1]):
    try: e=json.loads(line)
    except Exception: continue
    m=e.get('message') or {}
    role=m.get('role') or e.get('type')
    if role=='assistant':
        for c in m.get('content') or []:
            if c.get('type')=='tool_use':
                if DROP_TOOLS.search(c.get('name','')): dropped_ids.add(c.get('id')); continue
                out.append({'type':'tool_call','tool':c['name'],'input':json.loads(scrub(json.dumps(c.get('input'))))})
            elif c.get('type')=='text' and c.get('text','').strip():
                out.append({'type':'assistant_text','text':scrub(c['text'])[:4000]})
    elif role=='user':
        for c in (m.get('content') if isinstance(m.get('content'),list) else []):
            if c.get('type')=='tool_result' and c.get('tool_use_id') not in dropped_ids:
                cont=c.get('content'); txt=cont if isinstance(cont,str) else ' '.join(x.get('text','') for x in (cont or []) if isinstance(x,dict))
                out.append({'type':'tool_result','text':scrub(txt)[:3000]})
open(sys.argv[2],'w').write('\n'.join(json.dumps(x) for x in out)+'\n'); print(len(out))
