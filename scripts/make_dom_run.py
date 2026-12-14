"""Derived run <prefix>dom for the swept scale at the distance of the dominant cell (Section 4.3).
Copies <prefix>_clouddist.csv with D50_pc replaced by Ddom_pc and links <prefix>_stars.csv; then run
  python3 scripts/au_sweep.py <prefix>dom 0.5 <prefix>dom_clouddist.csv   -> <prefix>dom_sweep_dr4.csv
Usage: python3 scripts/make_dom_run.py data/work/lk3"""
import os, sys, pandas as pd
pre = sys.argv[1]
cd = pd.read_csv(pre + '_clouddist.csv'); cd['D50_pc'] = cd['Ddom_pc']
cd.to_csv(pre + 'dom_clouddist.csv', index=False)
if not os.path.exists(pre + 'dom_stars.csv'):
    os.symlink(os.path.basename(pre) + '_stars.csv', pre + 'dom_stars.csv')
print('wrote', pre + 'dom_clouddist.csv')
