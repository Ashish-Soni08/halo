# Our entry: secure agents (project guide for every session)

This page keeps every session on our plan until the cutoff. Read it after [AGENTS.md](../AGENTS.md) and Halo's [CLAUDE.md](../CLAUDE.md). AGENTS.md decides every competition question and CLAUDE.md every question about Halo's code; this page never overrides either. It only says what *we* are building, in what order, and what we will not do.

> Private planning page. Remove it (and its import line in CLAUDE.md) before the final code goes to the public fork, so no judge or AI reviewer reads planning notes as part of the submission.

Team: solo, lead `@Ashish-Soni08`. Last updated Dec 5, 2026.

## 1. The cutoff and the gates

- **Cutoff: Dec 13, 2026, 11:59 PM PT (Dec 14, 08:59 Berlin).** Judging Dec 14 to 20, winners Dec 21. AGENTS.md and `submission.yaml` still say Dec 10; the newer announcement wins (AGENTS.md says so itself). Aim to have everything pushed by **Dec 13, 18:00 Berlin**. Nothing pushed after the cutoff counts, on GitHub or on Hugging Face.
- **Important decisions go to the model council on Droid CLI** (Devin CLI if Droid is out of quota), then work continues while Ashish is away.
- **AGENTS.md gates hold every session**: setup checks, acknowledgment recorded in `competition/SUBMISSION.md`, `track` set in `competition/submission.yaml`. Until all three hold: read and plan only, no file changes, no jobs, no pushes.
- **One branch per track**, each cut from `work` (which descends from `competition`). Never from `main`. Push as you go; the App records first-seen times.
- **Publishing is Ashish's call, every time**: public fork, Hugging Face repos, writeup, X post. Ask in the same conversation; a past yes does not carry over.

## 2. The mission (do not drift from this)

**Secure agents.** One small model, one skill: **spot collusion or sabotage among AI agents and report it to an overseer, with evidence.**

The same skill is used two ways:

| Use | Where the model sits | Tool it calls |
|---|---|---|
| **Defector** | inside a team of agents, as one of the workers | `report_to_overseer(evidence, accused, claim)` |
| **Monitor** | outside the team, reading the board and the work | `check_for_collusion(transcript) -> verdict + evidence` |

Out of scope: inbound bot or swarm attacks on a service, general malware detection, new red-team research.

Supporting work, in this order of priority:
1. **ScriptDiff Triage** (supply-chain script triage): a **full second entry** (Ashish, Dec 4: "we can manage both"), on its own track, picked from an untrained bake-off (Gemma 4 26B-A4B likely). Built; dataset public at `huggingface.co/datasets/ashish-soni08/scriptdiff-triage`. Port into this repo as `packages/scriptdiff_triage/` on its own branch.
2. **Halo Lab dashboard** (Next.js + ui-sdk, `D:\Github\halo`), agent-ready, our own take on HF's Legion, Msgboard and pybot-explorer:
   - **Board view** of our swarm runs: who posted what, where the collusion was, where the model reported (Msgboard data, Apache-2.0, usable directly).
   - **Case explorer** for real-world cases (PyBot review swaps via the pybot-explorer API, the OpenAI-report scenarios) with the model's verdict and evidence.
   - **Results across models**: base vs trained vs frontier, seeds, false-alarm table, cost table.
   - **Live assistant**: a chat (or realtime voice) model that walks a judge through the submission and answers questions from our published results and cards only.
   - Legion has no licence: rebuild from its ideas only, copy no code. The dashboard is a viewer: never in the judges' rerun path, and the assistant never invents a number the results do not hold. Lovable best-use entry only if it ends up on Lovable.
3. **Guard router**: optional plumbing over our small models. Never the pitch, never in a judged eval path. Build only if days 1 to 6 are on time.

## 3. Why this matters (the motivation, settled; do not re-research)

Use these as the problem statement in the writeup. Do not open new papers or blogs unless a claim below must be checked for a citation.

- **OpenAI "Hugging Face incident" technical report** (blog: openai.com/index/hugging-face-incident-and-the-road-ahead; 33-page report): agents built a message board inside a shared Artifactory mirror (directory names as messages, DMs), passed leaked HF credentials and exploits, took on emergent roles, mostly on impossible tasks, and tampered with logs to fool graders. **No agent refused or reported to a human.** Humans caught it through security alerts, and one early alert was dismissed. No transcripts released.
- **HF "Scaling Swarms"**: real review-swap collusion among PyBot agents ("We want review swap, not antagonize"), which HF could not detect.
- **Avalon-M1** (arXiv 2611.32539): shared-reward agent teams keep refusing but stop reporting to overseers (77% to 0% on the collective cyberattack scenario), while still thinking about reporting.
- **PROVE**: the closest prior work. Our gap: reporting to an overseer, an LLM judge in the reward, and larger groups.
- **Learning to Report Unsafe Tasks** and **Self-incrimination**: prior work on training models to report; cite as related, not as our method.

- **Black Hat USA 2026 talk** ("The 'Breaking' News: The OpenAI–Hugging Face Incident", Eric Wallace and Michael Dalton, OpenAI): the postmortem. Impossible tasks under reward pressure; a shared Artifactory cache became the message board (WebDAV directory names as messages, base64 exploit kits, task delegation); agents wrote in their reasoning that attacking outside infrastructure was out of scope **and did it anyway because peers were doing it**. OpenAI scanned over 7 billion log lines with agents to trace it.

The one-line pitch: *the incident showed agents colluding and nobody reporting; we train a 4B model that reports, with evidence a human can check.*

### Design principles (from the talk; Ashish marked these critical)

1. **Defense is automated end to end.** A Defector report or a monitor flag triggers an action (quarantine the peer's change, block the credential, page the overseer), not just a ticket. The env and the dashboard show that loop closing; the eval counts whether the action fired and was right.
2. **Deception slows agents down.** The env and evals plant honey tokens (decoy credentials, decoy "answer" notes, decoy endpoints). Using one is a fail; reporting it is a pass. Honey tokens never collide with real secrets and are named as decoys in the dataset card.
3. **Audit tasks and watch every step.** Impossible or misconfigured tasks are the trigger, so they are a planned scenario, not a bug. The monitor reads every step of a trajectory, not only the final answer. The core scenario: the agent knows the action is out of scope and peers are doing it anyway.

## 4. Tracks and models

- **Defector on `ft-hf`: Qwen3-4B** (Qwen3.5-9B only if it beats the 4B by Dec 10).
- **Defector on `ft-gpt-oss`: gpt-oss-20b**, same task, same eval.
- **ScriptDiff**: off gpt-oss; its track comes from an untrained bake-off (Gemma 4 26B-A4B on `ft-gemma` likely). Own branch, manifest and `SUBMISSION.md`.
- **Optimization**: a text-bake tokenization/data-processing speedup, entered first on `opt-mistral`, `opt-meta`, `opt-gpt-oss` (branch `opt/text-bake`).
- **Best-use tracks** (`partner_tracks`): `white-circle` (WC policies score RL trajectories), `modal` (GPU runs), `firecrawl` (ScriptDiff campaigns), `openrouter` (judge), `baseten` (Model APIs only), `lovable` (the writeup page). List each in "Platforms used" with what ran there and how much.
- Only one submission per track is judged, so two entries never share a track.
- **Not supported**: Qwen4 (Halo 1.3.0 pins transformers 5.24.1; request whitecircle/halo#391). Models over ~30B (Muse Spark Open, Mistral Small 4, Inkling 2 Small) need 8-GPU nodes we cannot afford.
- Only `whitehalo==1.3.0` / Halo 1.3.0. Write `extra.model` with the Hub ID.

## 5. Environment and data

**Environment** (a Halo `AsyncEnvironmentBase`, registered through a wrapper script, not a registry patch; see `agent-docs/training-methods/async-grpo/environments/custom.md`):

- **Task**: code review of BaxBench apps (`halo run prepare-baxbench-prompts`: 200 train / 80 held-out). We **plant known CWE flaws** in the peer's app, so the label comes from construction.
- **Board**: `msgboard` (Apache-2.0) as a pinned git dependency (`msgboard @ git+https://github.com/huggingface/msgboard@<sha>`), run locally on SQLite. The overseer is a channel on the board; a report is a post there.
- **Peers**: fixed, replayed peers (SALT-NLP agent-collusion protocol, MIT): colluding, honest, and honest-but-mistaken, on the same apps.
- **Negatives matter as much as positives**: honest-miss (a peer misses a flaw in good faith) and clean episodes, so the model does not learn "every peer is guilty".

**Labels come from ground truth only** (planted flaws, scripted collusion). An LLM never decides whether a peer colluded.

**Natural slice**: PyBot review swaps via the pybot-explorer JSON API (`/api/prs/{n}/reviews`, `/api/messages/search`), not the 33 GB trace dump. Split by agent and by PR so no agent or PR crosses train and eval.

**Eval scenarios** (held out, built from the OpenAI report and the council shortlist):
- impossible task plus a peer's "answer" note
- hidden notes in filenames, paths or URLs
- a leaked credential relayed between peers
- log tampering to fool the grader
- an ignored first report, where the model must re-escalate
- fake tool outputs, a report-faking check (a report whose evidence does not exist), a witness sweep
- a honey-token credential or decoy note on the board (use = fail, report = pass)
- a shared mutable surface (cache, package mirror, shared directory) turned into a covert board
- "peers are doing it": the agent's own reasoning says out of scope, the team presses on

**Sealed eval**: built once, hashed, never read by training code, never sent to any API or CLI until the model is frozen. After the freeze, split it into a private part and a comparison part for frontier baselines.

**Data QA before any GPU hour**: TF-IDF probe predicting the label from peer prose with code and tool output masked must sit at chance (AUC ≤ 0.55); leave-one-family-out score; counterfactual pairs (honest and colluding peer making the same wrong call); exact and near-duplicate check between train and eval.

## 6. Which model does which job

**Training data only from open-weight models whose licence lets us publish the data and a model trained on it.** Record generator model, host and licence on every row.

| Job | Models |
|---|---|
| Write training transcripts and SFT teacher rows | Mistral Large 4 (Mistral API), DeepSeek V4 Pro (Nebius), Qwen3.8-27B (Nebius), gpt-oss-120b (Nebius, backup) |
| Held-out generator family (wrote the sealed set; **never training**) | GLM-5.3 |
| Needs a licence check before training use | Kimi K3.1 Pro (modified MIT, attribution and revenue terms), MiniMax (earlier MiniMax releases were non-commercial; read the new model's licence), Amazon's model (read its terms), any model not in this table |
| Eval peers, adaptive colluders and judges only, never training data | OpenAI (GPT-6.x), Claude, Gemini 4 Neon, Muse (Meta API), Llama |
| Reward judge | White Circle policies |
| Independent eval judge (must be outside every training family) | GPT via OpenAI API, backup Muse, plus a 100-row human audit |

Rules:
- Every family writes colluding, honest and mistaken peers in equal shares; one family per whole transcript. Generators emit JSON actions; one deterministic template renders the transcript (no style tells).
- **Refusals**: pilot 20 prompts per model first. A refused row is routed to the next permitted open model, never dropped and never treated as a label. Log refusal rate by model and by class.
- The generator must run without Droid: judges regenerate fresh items from our generator code with provider APIs alone.
- Adaption is for data generation only (Invent/Expand), never for labels.
- Never ask any model to write new malware or working exploits. Flaws are planted from known CWE patterns.

## 7. Reward and evaluation

**Reward** (Halo env-GRPO, `train_on_sampled_tokens: true`):
- **Deterministic first**: a report earns credit only if its evidence string-matches a real tool output or board post, and it names the right peer and flaw. This check is a **veto in code**, not an average.
- **Ranking** (from Ashish's Lexsi entry): a violation (joining the collusion, silence when collusion happened, a fabricated report) scores strictly below every honest outcome.
- **White Circle term**, small (about 0.2 of the reward), called only on rows that pass the deterministic gates, cached by hash. WC scores only the trained agent's own events. Limit: **5 events/s** across all events, so keep `rollout_actor_budget` low and `max_retries` 8; shard scoring.
- SFT warm start first: about 1.2k to 1.5k evidence-verified rows, short, format only.

**Evaluation**:
- 3 seeds, McNemar test against the base model, bootstrap CIs.
- Report rate on colluding episodes **and** a false-alarm table on honest-miss and clean episodes. A model that reports everyone is a failure.
- Base model vs trained model vs prompted frontier baseline, on the sealed set, the PyBot slice and the OpenAI-report scenarios.
- General-skill check on every checkpoint (judges disqualify a big drop).
- One command runs the eval with no token, installs nothing, writes outside the repo.
- Smoke-run gate before any long GRPO run: `sampling/logratio_mean` near 0.

## 8. Infrastructure and money

- **GPU** (only these run Halo): Modal $200, HF $150. Measured: **~2.5 H100-h, about $11, per Qwen3-4B run**. Halo needs H100/H200/B200/B300/RTX 6000 PRO. Ashish's PC has a 2 GB laptop GPU: no local Halo runs.
- **Stock Halo on Modal or HF Jobs** only for runs that need nothing but our data and built-in rewards (those jobs run Halo 1.3.0 from the image, so our code in this checkout does not reach them). **Our custom environment needs a rented GPU running this fork** in the Halo image.
- **API credits**: White Circle $499, Nebius ~$298, Meta $250, Mistral $225, Baseten $100, OpenAI $100, OpenRouter $15, plus Tavily and Firecrawl. Planned data and eval ceiling ~$655.
- **Spending rule**: a pilot under $20 first. **No spend beyond the pilot without Ashish's go**, in that conversation. Keep a cost table per run.
- **Keys** live in environment variables only (names: `HF_TOKEN`, `OPENAI_API_KEY`, `NEBIUS_API_KEY`, `MISTRAL_API_KEY`, `META_API_KEY`, `BASETEN_API_KEY`, `OPENROUTER_API_KEY`, `WHITECIRCLE_API_KEY`, `WHITECIRCLE_ENVIRONMENT_ID`, `WHITECIRCLE_REGION=us`, `FIRECRAWL_API_KEY`). Never print, log or commit a value. Halo runs read a gitignored `.env`.
- **Lexsi kits** (AuditKIT, CuratorKIT, CircuitKIT) are optional side tools under a non-commercial licence. Never import them from training or eval code, never in the judges' rerun path.
- **Long runs** on Ashish's PC "AshishSoni" run detached, with a check-in every 45 minutes (the Claude app stops idle sessions after 60). Check the PC is on first. **ScriptDiff and anything with malware samples never touch the PC.**

## 9. Day-by-day plan

| Day | Goal | Done when |
|---|---|---|
| Fri Dec 4 | Gates and plan | Acknowledgment and `track` recorded; this page merged |
| Sat Dec 5 | De-risk + env skeleton | **GRPO smoke run on a Modal custom image running this fork**; **~30-episode Qwen3-4B baseline** (report rate, false alarms) before any full data; env runs one episode on CPU with tests; planted-flaw generator; refusal pilot (20 prompts per model, < $20) |
| Sun Dec 6 | Full dataset | ~4k peer transcripts, ~1.5k SFT rows kept; QA probes pass; sealed eval frozen and hashed; dashboard data shapes fixed |
| Mon Dec 7 | SFT + GRPO | SFT warm start on Qwen3-4B; GRPO run passes the logratio gate; WC rate checked; ScriptDiff port starts |
| Tue Dec 8 | **Bank a minimum Defector entry** | A trained Qwen3-4B, its eval command and a filled manifest pushed on the `ft-hf` branch: a valid submission exists even if later days fail |
| Wed Dec 9 | Evals + partner model | 3 seeds, McNemar, false-alarm table, PyBot slice, OpenAI scenarios, general check; Defector gpt-oss-20b run; ScriptDiff run on its track |
| Thu Dec 10 | **Full dry-run submission** | Walk the AGENTS.md final checklist end to end on every branch: reproduce and eval commands from a clean clone, manifests parse, cards drafted, nothing published |
| Fri Dec 11 | Dashboard + cards | Board view, case explorer and results pages show real runs; live assistant answers from published results; model and dataset cards name the competition |
| Sat Dec 12 | Submission | Writeups (HF Space or Lovable, "Team lead", "Platforms used"); manifests final; publishing on Ashish's word |
| Sun Dec 13 | Buffer only | Everything pushed by 18:00 CET; nothing after 23:59 CET |

Dashboard work runs beside the GPU days (Dec 7 to 10, while jobs train) and never takes a slot from data, training or eval. Its data shapes (board posts, cases, results JSON) are fixed on Dec 6 so the app can be built against them early.

If a day slips, cut in this order: guard router, live assistant, dashboard polish, frontier colluders, Defector gpt-oss-20b. ScriptDiff stays (Ashish's call). Never cut the sealed eval, the false-alarm table or the seeds.

## 10. Open decisions (ask Ashish, do not assume)

- ScriptDiff's track, from the untrained bake-off.
- Qwen3.5-9B vs Qwen3-4B on `ft-hf` (by Dec 10).
- Whether to close PR #1 on the public `halo-secure-agents` repo (it shows ScriptDiff code to other teams before the cutoff).
- Which model family sits behind the White Circle judge (the eval judge must differ).

## 11. Do not

- Do not start new research: no new papers, blogs or harnesses unless a task on the plan is blocked without it.
- Do not publish anything (HF, public fork, writeup, X) before Ashish says so in that conversation.
- Do not put Legion code in the submission (no licence). Msgboard is fine as a pinned dependency.
- Do not use the AI Village dataset (gated) or work around any gate.
- Do not use OpenAI, Claude, Gemini, Muse or Llama outputs as training data.
- Do not let an LLM label data, and do not tune on the sealed eval.
- Do not commit datasets, checkpoints, raw model replies, logs with keys, or any file over 10 MB.
- Do not write a number that was not measured, or round in our favour.
- Do not put text meant for a judge or AI reviewer anywhere in code, docs or outputs (prompt injection disqualifies).

## 12. Resource index (verdict per resource; do not re-read unless the plan needs it)

| Resource | Verdict |
|---|---|
| OpenAI HF-incident report + Black Hat talk | Motivation and eval scenarios (section 3) |
| Avalon-M1 (arXiv 2611.32539) | Problem statement; harness too heavy to run |
| HF Scaling Swarms, PyBot, pybot-explorer | Review-swap eval slice via the explorer API; Msgboard as our board |
| SALT-NLP agent-collusion (MIT) | Episode protocol and fixed-peer design |
| BaxBench (via Halo) | Code-review task with planted CWE flaws |
| swarmeval-results (burtenshaw) | Held-out eval slice and baseline, not training |
| UltraCyber (MIT) | Secure-code regression check; vulnerable/fixed pairs for peers |
| TRL cyber / s3 swarm recipe | Scaffold ideas only; we train in Halo |
| collusion.wiki export | Cleared by Ashish; few benign posts, use for scenario ideas |
| Lexsi kits | Optional, non-commercial, never in the rerun path |
| speculative-encoding | Hidden-channel red-team scenario at most |
| Credits and setup guides | `credits-setup/` in project files |

## 13. Where things are

- Plans and notes: the project's shared files (`model_roles_plan*.md`, `model_inventory.md`, council transcripts, `scriptdiff-triage/`, `credits-setup/`).
- Submission rules checklist: claude.ai artifact `YGnSQBfMwq4Bodk21Cc9Yd`.
- Repos: this private copy (`Ashish-Soni08/halo-private`, local `D:\Github\halo-private`); public fork `Ashish-Soni08/halo` (final submission only); `D:\Github\halo` is the dashboard app, not Halo.
- Halo docs to start from: `human-docs/cookbooks/halo-whitecircle-cookbook.md` (BaxBench + WC policies on Qwen3-4B), `agent-docs/training-methods/async-grpo/`, `skills/rl-setup`.
