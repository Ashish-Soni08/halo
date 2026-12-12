# ScriptDiff on Gemma: data, contamination and leak audits

Three checks on the data behind the ft-gemma entry. Each has a script that reads public data only, and its output is
under [`artifacts/`](artifacts/).

## 1. Train against eval: exact and near duplicates

```bash
python packages/scriptdiff_triage/scripts/contamination_check.py --offline-rows offline_grpo_train.jsonl
```

The training side is the train, dev and `train_chaindrop` splits of `ashish-soni08/scriptdiff-triage@v0.2.0`, plus
the 232 graded rows the adapter trained on (1,563 rows in all). The test side is the 756-item eval split. Pass
`--test fresh.jsonl` to check fresh items the same way. The script exits 1 on any exact overlap or near duplicate
above `--max-jaccard` (0.5).

| Check | Result |
| --- | --- |
| Shared item ids | 0 |
| Shared prompts (whitespace-normalised) | 0 |
| Shared packages, package families, campaigns | 0, 0, 0 |
| Highest Jaccard share of changed diff lines, any eval item vs any train item | 0.25 |

The near-duplicate measure compares the sets of added and removed diff lines of at least 8 characters. It leaves out
`"version"` bumps and lines that occur in more than 50 train items, since every release shares those. The nearest
pairs are benign releases that share a few dependency lines. Report: [`artifacts/contamination-eval.json`](artifacts/contamination-eval.json).

What this does not rule out: 65 of the 189 eval attacks descend from Shai-Hulud worm campaigns whose earlier waves
are in train. The campaigns, packages and payload text differ, but the malware family is shared. The writeup reports
the "lineage seen" and "lineage unseen" slices apart (on unseen campaigns both models catch 75%).

## 2. Did the eval incidents leak to the web before their first-seen date? (Linkup Rewind)

```bash
LINKUP_REWIND_API_KEY=... python packages/scriptdiff_triage/scripts/linkup_leak_audit.py OUT_DIR
```

[Linkup Rewind](https://www.linkup.so) searches the web as it stood on a chosen date. The script sends only package
names, versions and dates, never diffs or incident names.

- **Sample:** 31 eval hijacks, up to 3 distinct packages per campaign, all 15 campaigns (`random.Random(0)`).
- **Queries:** `"<package> <version>"` and `"<package> npm package"`.
- **Clean arm:** as of the day before the campaign was first seen.
- **Late control:** as of 2026-12-06.
- **Flags:** strong means the package, the version and an attack word appear within 400 characters of each other;
  weak means the package and an attack word.
- **Dating:** for each campaign, the first strong mention of `"<package> <version> malicious"`, found by binary search
  over the date.
- 188 calls on Dec 7.

| Arm | Queries | Strong | Weak | Results dated after the cutoff |
| --- | ---: | ---: | ---: | ---: |
| Clean (day before first seen) | 62 | 0 | 4 | 0 |
| Late control (2026-12-06) | 62 | 11 | 5 | n/a |

- **The 4 weak clean hits are false positives.** They were checked by hand: an OpenSearch press release, and 2022
  articles on the node-ipc protestware, which is earlier history of that package and not this campaign.
- **The detector works.** The late control gives strong hits for 6 campaigns: axios, Bitwarden CLI, Cline,
  MemTensor, node-ipc and the Red Hat wave. It gives only weak hits for 4 more and nothing for the other 5.
- **First mention:** axios and Bitwarden CLI the same day the attack was first seen, MemTensor 2 days later, Cline 3
  days later and node-ipc 6 days later.
- **Gaps in coverage:** for the other 10 campaigns (the wide worms, Mastra, GlassWorm, Velora), the dating query
  found no mention even by Dec 6.

**Reading:** the day before first seen is clean. This does not show that the base model never saw these incidents in
pretraining: Rewind gives strong coverage of only 6 of the 15 campaigns even in hindsight.

**Records:**
- the per-query audit is [`artifacts/linkup/audit.jsonl`](artifacts/linkup/audit.jsonl);
- the dating is [`artifacts/linkup/dating.json`](artifacts/linkup/dating.json);
- the response cache holds page excerpts and is not redistributed.

A rerun with a key queries Rewind again. From the cache, with no calls, the clean arm gives the same flag on all 62 queries. The cache keeps only the first 4,000 characters of each page, so the late arm and the dating need live calls.

A related check sits in the writeup: masking package names in all 756 eval prompts kept the adapter's gain.

## 3. 100 training rows, read against the dataset and the reward

```bash
python packages/scriptdiff_triage/scripts/audit_sample.py      # random.Random(20261212).sample(rows, 100)
```

The adapter trained on 232 graded groups (`data/offline_grpo_train.jsonl` in
`ashish-soni08/scriptdiff-gemma-offline-grpo`). The script samples 100 of them and checks each one in code.

| Check, on 100 sampled groups | Pass |
| --- | ---: |
| Item is in the v0.2.0 train split, not dev or eval | 100 |
| User turn is the train item's prompt, byte for byte | 100 |
| System turn is `scriptdiff_triage.prompts.SYSTEM_PROMPT` | 100 |
| Gold verdict matches the item's label | 100 |
| Every stored reward equals what `reward.score_reply` gives the stored reply today | 100 |
| 24 replies per group | 100 |

- **Composition:** 51 benign and 49 malicious groups. The malicious ones come from 6 campaigns: Shai-Hulud 2 (33),
  Shai-Hulud (8), eslint-config-prettier (3), asyncapi-jscrambler (2), nx s1ngularity (2) and rspack/vant (1).
- **Malicious behaviour tags:** credential theft 43, install hook 5, cryptominer 1.
- Report: [`artifacts/audit100.json`](artifacts/audit100.json).

What a reader will notice, from reading the first five sampled groups and counting over all 100:

1. **On most malicious groups the verdict is never in doubt.** In 42 of the 49, all 24 base replies already say
   malicious. The reward varies only on the behaviour tag (1.0 for credential theft against 0.88 for install hook or
   remote loader) and on the evidence and host fields. These groups teach the tag, so the adapter's jump in tag
   accuracy (0.30 to 0.77) is mostly a learned prior toward credential theft, as the writeup says.
2. **The benign groups carry the false-alarm signal.**
   - 24 of the 51 have at least one reply that escalates as suspicious, and 13 have at least one that calls the
     release malicious. Those replies score near 0 against 1.0 for a correct no-action reply.
   - Example: sampled group 4 is `@toptal/picasso-quote` jumping from 2.0.11 to 100.0.0. One reply escalates on the
     odd version jump and 23 say benign.
   - This is where the drop in benign alarms comes from.
3. **Hosts come out defanged.** Replies copy the `.invalid` hosts from the diff, sometimes with URL paths attached.
   The host term is scored on the host alone.
4. **No model other than base Gemma wrote any reply.** No reply contains code: the answer schema has no code field.
