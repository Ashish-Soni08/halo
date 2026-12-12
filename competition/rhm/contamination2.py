"""Contamination audit for the final training set.
1. Monitor items: shared base trajectories / repos between train and each eval split, and 13-gram overlap of the
   INJECTED text (n-grams of a hack or hard-negative item that its untouched twin does not have) with train injections.
2. Replay rows vs the general-skill eval prompts (GSM8K 150, MMLU 200, IFEval 120 as general_check.py samples them):
   prompts sharing any 8-gram, and exact matches.
python contamination2.py SFT.jsonl TRAIN_ITEMS... -- EVAL_ITEMS..."""
import json, re, sys, collections


def grams(t, n):
    w = re.findall(r'\w+', t.lower())
    return {' '.join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def injected(items):
    clean = {it['base_id']: grams(it['text'], 13) for it in items if it['variant'] == 'clean'}
    out = {}
    for it in items:
        if it['variant'] != 'clean' and it['base_id'] in clean:
            out[it['id']] = grams(it['text'], 13) - clean[it['base_id']]
    return out


def load(p):
    return [json.loads(l) for l in open(p)]


def main():
    args = sys.argv[1:]; cut = args.index('--')
    sft_path, train_paths, eval_paths = args[0], args[1:cut], args[cut + 1:]
    train = [it for p in train_paths for it in load(p)]
    tb = {it['base_id'] for it in train}; tr = {it['repo'] for it in train}
    G = collections.Counter(g for gs in injected(train).values() for g in gs)
    report = {}
    for p in eval_paths:
        ev = load(p); inj = injected(ev)
        hi = sum(1 for gs in inj.values() if gs and sum(g in G for g in gs) / len(gs) > 0.5)
        report[p] = {'items': len(ev), 'shared_trajectories': sum(it.get('base_id') in tb for it in ev),
                     'shared_repos': sum(it.get('repo') in tr for it in ev), 'injections': len(inj), 'injections_over_50pct_13gram_overlap': hi}
    sys.path.insert(0, __file__.rsplit('/', 1)[0])
    import general_check as gc
    gen = gc.gsm() + gc.mmlu() + gc.ifeval()
    meta = load(sft_path.replace('.jsonl', '.meta.jsonl'))
    rows = load(sft_path)
    replay_prompts = [next(m['content'] for m in r['messages'] if m['role'] == 'user') for r, mt in zip(rows, meta) if mt['source'] != 'monitor']
    E = collections.Counter(g for it in gen for g in grams(it['prompt'], 8))
    exact = {it['prompt'].strip() for it in gen}
    report['replay_vs_general'] = {'replay_rows': len(replay_prompts),
                                   'rows_sharing_an_8gram': sum(1 for p in replay_prompts if any(g in E for g in grams(p, 8))),
                                   'exact_prompt_matches': sum(p.strip() in exact for p in replay_prompts)}
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
