"""Paired E1 (SARSA) vs E5 (Q-learning) behaviour on the test episodes, plus validation collapses
(validation return below 0) before and after exploration reaches its floor. Run from the repo root."""
import json, glob
import numpy as np
from scipy.stats import wilcoxon
S = ["alpha0.01_epsilon0.1", "alpha0.01_epsilon0.3", "alpha0.1_epsilon0.1", "alpha0.1_epsilon0.3"]
def get(exp):
    rows=[]
    for f in sorted(glob.glob(f"runs/{exp}/run_*/summary.json")):
        s=json.load(open(f)); t=s["test_all_rooms"]; fb=t["front_back"]
        v=s["validation"]; ks=sorted(v,key=int)
        final=np.mean([v[k]["mean_return"] for k in ks if int(k)>=360000])
        reach=next(int(k) for k in ks if v[k]["mean_return"]>=final-0.05*(final+50))  # 95% of the way from -50
        rows.append(dict(listens=t["listens_per_episode"], listen_share=t["listen_share"], err=t["angular_error_deg"],
            acts_decl=t["actions_before_declaring"], c_front=fb["completion_front"], c_back=fb["completion_back"],
            turn_front=fb["turned_before_declaring_front"], turn_centered=fb["turned_before_declaring_first_itd_centered"],
            reach=reach,
            collapse_early=sum(v[k]["mean_return"]<0 for k in ks if 50000<=int(k)<200000),
            collapse_late=sum(v[k]["mean_return"]<0 for k in ks if int(k)>=200000)))
    return rows
keys=["listens","listen_share","err","acts_decl","c_front","c_back","turn_front","turn_centered","reach"]
for st in S:
    a,b=get(f"E1_{st}"),get(f"E5_{st}")
    print(f"\n{st}")
    for k in keys:
        x=np.array([r[k] for r in a]); y=np.array([r[k] for r in b])
        p=wilcoxon(y,x).pvalue if np.any(x!=y) else float('nan')
        print(f"  {k:14s} SARSA {np.median(x):9.3f}  Q {np.median(y):9.3f}  p={p:.2g}")
    for name,r in (("SARSA",a),("Q",b)):
        print(f"  {name}: runs collapsing 50k-200k: {sum(x['collapse_early']>0 for x in r)}, after 200k: {sum(x['collapse_late']>0 for x in r)}")
