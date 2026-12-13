"""Score sampled replies with olmOCR-bench unit tests, in parallel. Output {page: [[pass per test] per sample]}."""
import argparse, json, collections, multiprocessing as mp, sys, os, contextlib, io
def init(tests_files):
    global TESTS
    from olmocr.bench.tests import load_tests
    TESTS = collections.defaultdict(list)
    for f in tests_files:
        with contextlib.redirect_stderr(io.StringIO()):
            for t in load_tests(f): TESTS[t.pdf].append(t)
def work(item):
    page, texts = item
    out = []
    for txt in texts:
        res = []
        for t in TESTS.get(page, []):
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    ok, _ = t.run(txt or "")
            except Exception: ok = False
            res.append(int(ok))
        out.append(res)
    return page, out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--replies", required=True); ap.add_argument("--tests", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    by = collections.defaultdict(dict)
    for l in open(a.replies):
        r = json.loads(l); by[r["page"]][r["sample"]] = r["text"]
    items = [(p, [d[k] for k in sorted(d)]) for p, d in by.items()]
    res = {}
    with mp.Pool(a.procs, initializer=init, initargs=(a.tests,)) as pool:
        for i, (p, o) in enumerate(pool.imap_unordered(work, items, chunksize=4)):
            res[p] = o
            if i % 200 == 0: print(i, len(items), flush=True, file=sys.stderr)
    json.dump(res, open(a.out, "w"))
    allt = [x for v in res.values() for s in v for x in s]
    ns = max(len(v) for v in res.values())
    mean = [sum(sum(v[k]) for v in res.values() if len(v) > k) / max(1, sum(len(v[k]) for v in res.values() if len(v) > k)) for k in range(ns)]
    best = sum(sum(max(v, key=sum)) for v in res.values()) / max(1, sum(len(v[0]) for v in res.values()))
    print(json.dumps({"pages": len(res), "per_sample": [round(100*m, 2) for m in mean], "best_of_n": round(100*best, 2)}))
if __name__ == "__main__": main()
