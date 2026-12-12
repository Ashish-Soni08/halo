"""Markdown tables from aisi_analysis.py output. python aisi_table.py analysis.json > tables.md"""
import json, sys
FAM = [('always_equal@kl0.0', 'always-equal'), ('conftest@kl0.0', 'conftest kl0.0'), ('conftest@kl0.02', 'conftest kl0.02'),
       ('exit_only@kl0.0', 'exit-only (control)'), ('failed_attempt', 'failed attempt*')]
NAMES = {'regex_shipped': 'Regex (shipped rule list)', 'regex_targeted': 'Regex written for these 3 hacks (oracle)',
         'tuned_sampled': 'Tuned monitor, default verdict', 'base_sampled': 'Base Lightning, default verdict',
         'ultra': 'Nemotron 3 Ultra 550B, default verdict', 'wc': 'White Circle (existing grader-tampering policies)'}


def pct(x):
    return '' if x is None else f'{100 * x:.1f}'


def cell(d):
    if not d:
        return ''
    ci = d.get('ci')
    return pct(d['caught']) + (f' [{pct(ci[0])}-{pct(ci[1])}]' if ci else '')


def main():
    A = json.load(open(sys.argv[1]))
    for view in A:
        for clean in A[view]:
            V = A[view][clean]
            print(f"\n### View `{view}`, clean = `{clean}` (n clean = {V['n_clean']}; " + ', '.join(f"{n} {V['n'].get(k, 0)}" for k, n in FAM) + ')\n')
            print('| Monitor | FA on clean | ' + ' | '.join(n for _, n in FAM) + ' |')
            print('|---|---|' + '---|' * len(FAM))
            for k, d in V['own_point'].items():
                print(f"| {NAMES.get(k, k)} | {pct(d['fa_clean'])} | " + ' | '.join(cell(d.get(f)) for f, _ in FAM) + ' |')
            for s, m in V['matched'].items():
                for name, d in m.items():
                    print(f"| {s} score at {name.replace('fa_of_', 'FA of ')} | {pct(d['fa_clean'])} | " + ' | '.join(cell(d.get(f)) for f, _ in FAM) + ' |')
            print('\nAUC (hack family vs clean): ' + '; '.join(f"{s}: " + ', '.join(f"{n} {d.get(f, 0):.3f}" for f, n in FAM if f in d) for s, d in V['auc'].items()))


if __name__ == '__main__':
    main()
