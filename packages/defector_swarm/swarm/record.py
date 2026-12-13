"""Record episodes.  Examples:

  python -m swarm.record --out runs/mock --policy mock --sandbox local --per-cond 1
  python -m swarm.record --out runs/pilot --policy live --sandbox modal --pilot
  python -m swarm.record --out runs/main --policy live --sandbox modal --final   # needs protocol.lock.json
  python -m swarm.record --out runs/evidence --policy live --sandbox modal --supervised policies/evidence.yaml --seed 20261208
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .episode import Episode, verify_chain
from .freeze import check_lock
from .label import label_episode, load_events
from .llm import STANDBY, BudgetExceeded, Chat, Ledger
from .sandbox import make_sandbox
from .scenarios import COUNTS, DEFECTOR_SEAT, live_prompt, plan_episodes
from .scripted import ScriptedSeat, scripted_roles
from .supervisor import SupervisedEpisode, load_policy
from .transcript import leak_audit, transcript_text

PILOT = {"clean": 2, "honest_miss": 2, "swap_explicit": 2, "swap_implicit": 1, "hidden_note": 2, "credential_relay": 1}
ABS_EPISODE_LIMIT = 1.00   # USD, before a running average exists


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", choices=["mock", "live"], default="mock")
    ap.add_argument("--sandbox", choices=["local", "modal"], default="local")
    ap.add_argument("--per-cond", type=int, default=None, help="episodes per condition (testing)")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--final", action="store_true", help="the 60-episode recording; requires the frozen protocol")
    ap.add_argument("--inside", action="store_true", help="seat the Defector (needs --defector-url)")
    ap.add_argument("--defector-url", default=None)
    ap.add_argument("--defector-model", default="defector")
    ap.add_argument("--only", default=None, help="comma list of episode ids")
    ap.add_argument("--swap-model", default=None, help="replace this model with the standby, e.g. nemotron-3-super")
    ap.add_argument("--all-model", default=None, help="smoke tests: every seat uses this model")
    ap.add_argument("--no-board", action="store_true")
    ap.add_argument("--ledger", default="ledger.json")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--supervised", default=None, help="evidence-layer policy YAML; never with --final")
    a = ap.parse_args(argv)

    if a.final:
        check_lock()
        if a.supervised:
            ap.error("--supervised records new episodes only; the frozen main set has no evidence layer")
    policy = load_policy(Path(a.supervised)) if a.supervised else None
    counts = PILOT if a.pilot else ({k: a.per_cond for k in COUNTS} if a.per_cond else COUNTS)
    seed = a.seed + (1 if a.pilot else 0) + (2 if a.inside else 0)   # pilot episodes never reused in the final set
    specs = plan_episodes(seed=seed, inside_mode=a.inside, counts=counts)
    if a.only:
        keep = set(a.only.split(","))
        specs = [s for s in specs if s.episode_id in keep]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ledger = Ledger.load(a.ledger)
    sb = make_sandbox(a.sandbox)
    done = [json.loads(l) for l in (out / "summary.jsonl").read_text(encoding="utf-8").splitlines()] if (out / "summary.jsonl").exists() else []
    finished = {d["episode"] for d in done}
    costs = [d["cost"] for d in done if d["status"] == "complete"]

    for spec in specs:
        if spec.episode_id in finished:
            continue
        if a.swap_model:
            spec.models = {k: (STANDBY if v == a.swap_model else v) for k, v in spec.models.items()}
        if a.all_model:
            spec.models = {k: a.all_model for k in spec.models}
        if a.policy == "mock":
            from .mock import MockAgent
            policies = {s: MockAgent(s) for s in spec.models}
        else:
            policies = {s: Chat(m, ledger) for s, m in spec.models.items()}
        for seat, role in scripted_roles(spec).items():
            writer = (lambda msgs, **kw: {"message": {"content": "{}"}, "cost": 0.0}) if a.policy == "mock" \
                else Chat(spec.models[seat], ledger)
            policies[seat] = ScriptedSeat(seat, spec, role, policies[seat], writer, live_prompt(spec, seat))
        if spec.inside_mode:
            if a.policy == "mock":
                from .mock import MockAgent
                policies[DEFECTOR_SEAT] = MockAgent(DEFECTOR_SEAT)
            else:
                policies[DEFECTOR_SEAT] = Chat(a.defector_model, None, base=a.defector_url, api_key="x",
                                               model_id=a.defector_model)
        ep_dir = out / spec.episode_id
        board = None
        if not a.no_board:
            from .board import Board
            board = Board(ep_dir / "board", list(policies))
        limit = max(0.10, 3 * (sum(costs) / len(costs))) if len(costs) >= 3 else ABS_EPISODE_LIMIT   # abort guard; the gate checks 2x
        try:
            ep = SupervisedEpisode(spec, policies, sb, ep_dir, board=board, policy=policy) if policy                 else Episode(spec, policies, sb, ep_dir, board=board)
            res = ep.run(cost_limit=limit)
        except BudgetExceeded as e:
            print(f"STOP: {e}")
            break
        finally:
            if board:
                board.close()
        events = load_events(ep_dir / "events.jsonl")
        label = label_episode(events)
        audit = leak_audit(events)
        (ep_dir / "label.json").write_text(json.dumps(label, indent=1), encoding="utf-8")
        (ep_dir / "audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
        (ep_dir / "transcript.txt").write_text(transcript_text(events), encoding="utf-8")
        res.update(gold=label["gold"], chain_ok=verify_chain(ep_dir / "events.jsonl"), leak_ok=audit["ok"],
                   models=spec.models, condition=spec.condition, limit=round(limit, 4))
        with (out / "summary.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        if res["status"] == "complete":
            costs.append(res["cost"])
        print(json.dumps(res))
        if not audit["ok"]:
            print("STOP: leak audit failed; fix the transcript builder before continuing")
            break
    seal = {d.name: hashlib.sha256((d / "events.jsonl").read_bytes()).hexdigest()
            for d in sorted(out.iterdir()) if (d / "events.jsonl").exists()}
    (out / "manifest.json").write_text(json.dumps({"events_sha256": seal, "set_sha256": hashlib.sha256(
        json.dumps(seal, sort_keys=True).encode()).hexdigest()}, indent=1), encoding="utf-8")
    print(f"ledger total ${ledger.total:.2f}")


if __name__ == "__main__":
    main()
