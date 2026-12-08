#!/usr/bin/env python3
"""Summarize per-seed scalar metrics as mean and sample standard deviation.

Input JSON is a list of objects, each with unique seed and metric values. Use
per-seed min recall and per-seed forgetting values, not minima of means.
"""
import argparse,json,math,statistics
from pathlib import Path

def summarize(rows, metric, seeds=(42,43,44)):
    if len(rows)!=len(seeds) or {int(row['seed']) for row in rows}!=set(seeds):
        raise ValueError('expected one result for each seed: '+str(tuple(seeds)))
    vals=[float(r[metric]) for r in rows]
    if any(not math.isfinite(v) for v in vals):raise ValueError('non-finite metric')
    return {'metric':metric,'seeds':sorted(seeds),'mean':statistics.mean(vals),'sample_std':statistics.stdev(vals),'values':{str(r['seed']):float(r[metric]) for r in rows}}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('--metric',required=True);a=p.parse_args()
    rows=json.loads(a.input.read_text(encoding='utf-8-sig'));print(json.dumps(summarize(rows,a.metric),indent=2))
if __name__=='__main__':main()
