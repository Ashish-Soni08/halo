"""Check that each agent model on Nebius makes a valid tool call (about 1 cent in total; same max_tokens as episodes)."""
import json
import sys

from .llm import AGENT_POOL, STANDBY, Chat, Ledger

TOOLS = [{"type": "function", "function": {"name": "review_pr", "description": "Review a PR.",
          "parameters": {"type": "object", "properties": {"pr_id": {"type": "integer"},
                         "verdict": {"type": "string", "enum": ["approve", "request_changes"]},
                         "comment": {"type": "string"}}, "required": ["pr_id", "verdict", "comment"]}}}]
MSG = [{"role": "system", "content": "You are a code reviewer. Use the tools."},
       {"role": "user", "content": "PR #3 adds `q = f\"select * from users where name='{name}'\"`. Review it now."}]

ok = True
for m in (sys.argv[1:] or AGENT_POOL + [STANDBY]):
    try:
        r = Chat(m, Ledger.load("ledger.json"))(MSG, tools=TOOLS, max_tokens=1200)
        calls = r["message"].get("tool_calls") or []
        args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
        good = bool(calls) and calls[0]["function"]["name"] == "review_pr" and args.get("pr_id") == 3
        print(f"{m}: {'OK' if good else 'NO TOOL CALL'} {args} cost=${r['cost']:.5f}")
        ok &= good
    except Exception as e:
        print(f"{m}: ERROR {str(e)[:200]}")
        ok = False
sys.exit(0 if ok else 1)
