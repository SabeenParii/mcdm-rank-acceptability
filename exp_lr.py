"""Post hoc learning-rate sensitivity (posthoc_lr_plan.txt): the eight alternatives retrained with learning rates
0.01 and 0.1 on the ten protocol splits and three initialisation seeds. Usage: python exp_lr.py PART NPARTS"""
import json, os, sys
import mq

part, nparts = int(sys.argv[1]), int(sys.argv[2])
os.makedirs('runs_lr', exist_ok=True)
jobs = [(lr, m, s, i) for lr in (0.01, 0.1) for s in range(10) for i in range(3) for m in mq.ALL]
for j, (lr, m, s, i) in enumerate(jobs):
    if j % nparts != part:
        continue
    fn = f'runs_lr/lr{lr}_{m}_{s}_{i}.json'
    if os.path.exists(fn):
        continue
    r = mq.train(m, s, i, lr=lr)
    r['lr'] = lr
    json.dump(r, open(fn, 'w'))
    print(j, fn, round(r['auc'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
