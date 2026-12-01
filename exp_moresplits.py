"""Post hoc check requested in the third pre-submission review: the 8 models trained on 10 further splits (seeds 10 to 19)
with the same 3 initialisation seeds and settings, so that the rank acceptability can be recomputed with 20 splits.
Usage: python exp_moresplits.py PART NPARTS"""
import json, os, sys
import mq

part, nparts = int(sys.argv[1]), int(sys.argv[2])
os.makedirs('runs_more', exist_ok=True)
jobs = [(m, s, i) for s in range(10, 20) for i in range(3) for m in mq.ALL]
for j, (m, s, i) in enumerate(jobs):
    if j % nparts != part:
        continue
    fn = f'runs_more/{m}_{s}_{i}.json'
    if os.path.exists(fn):
        continue
    r = mq.train(m, s, i)
    json.dump(r, open(fn, 'w'))
    print(j, fn, round(r['auc'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
