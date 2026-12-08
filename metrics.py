#!/usr/bin/env python3
"""Metrics from a pooled long-form confusion matrix; input columns true,pred,count."""
import argparse,csv,json,math
from pathlib import Path

def metrics(rows, classes):
    labels=list(classes)
    if not labels or len(set(labels)) != len(labels): raise ValueError('classes must be unique and nonempty')
    cells={(a,b):0 for a in labels for b in labels}
    for truth,pred,count in rows:
        if truth not in labels or pred not in labels: raise ValueError('matrix label outside active classes')
        if not isinstance(count,int) or count<0: raise ValueError('counts must be nonnegative integers')
        cells[truth,pred]+=count
    total=sum(cells.values())
    if not total: raise ValueError('empty confusion matrix')
    recalls=[]; f1=[]
    for label in labels:
        support=sum(cells[label,p] for p in labels)
        if not support: raise ValueError('class has no true support: '+label)
        tp=cells[label,label]; predicted=sum(cells[t,label] for t in labels)
        recalls.append(tp/support)
        f1.append(2*tp/(support+predicted) if support+predicted else 0.)
    return {'balanced_accuracy':sum(recalls)/len(recalls),'macro_f1':sum(f1)/len(f1),
            'min_recall':min(recalls),'accuracy':sum(cells[c,c] for c in labels)/total,
            'recall':dict(zip(labels,recalls)),'support':total}

def forgetting(matrix):
    """matrix[i][j] is BA for task j after stage i; j <= i, fractions."""
    t=len(matrix)-1
    if t<1: raise ValueError('need at least two stages')
    for i,row in enumerate(matrix):
        if len(row)!=i+1 or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 or v>1 for v in row):
            raise ValueError('expected triangular finite BA fractions in [0,1]')
    return sum(max(matrix[i][j] for i in range(j,t+1))-matrix[t][j] for j in range(t))/t

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confusion',type=Path,required=True);p.add_argument('--classes',nargs='+',required=True)
    a=p.parse_args()
    with a.confusion.open(encoding='utf-8-sig',newline='') as f:
        rows=[(r['true'],r['pred'],int(r['count'])) for r in csv.DictReader(f)]
    print(json.dumps(metrics(rows,a.classes),indent=2))
if __name__=='__main__':main()
