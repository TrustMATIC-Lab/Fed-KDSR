#!/usr/bin/env python3
"""Evaluate a federated comparator final checkpoint on the paper validation cohort."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def predict(data,model,cohort,device,batch_size=256):
    import torch
    n=data.num_classes; cm=[[0]*n for _ in range(n)]; model.to(device).eval();model.set_active_classes(len(cohort['classes']))
    with torch.no_grad():
        for start in range(0,len(cohort['entries']),batch_size):
            rows=cohort['entries'][start:start+batch_size]
            x=data.batch([(r['key'],r['label']) for r in rows]).to(device)
            pred=model(x).argmax(1).cpu().tolist()
            for row,yhat in zip(rows,pred):cm[int(row['label'])][int(yhat)]+=1
    return cm

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',required=True,choices=('fedavger','fedclass','refed_cb','fedprok_er_cb'))
    p.add_argument('--scenario',required=True,choices=('pu_standard_cil5','pu_industrial4','hust_scheme1','hust_scheme2'))
    p.add_argument('--seed',required=True,type=int,choices=(42,43,44));p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--trust-checkpoint',action='store_true');p.add_argument('--profile-dir',default='');p.add_argument('--cache-path',default='');p.add_argument('--hust-data-root',default='')
    p.add_argument('--work-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--torch-threads',type=int,default=4)
    a=p.parse_args()
    if a.work_dir.exists() or a.output.exists():p.error('Choose new work and output paths')
    if a.scenario.startswith('pu_') and (not a.profile_dir or not a.cache_path):p.error('PU requires profile and cache')
    if a.scenario.startswith('hust_') and not a.hust_data_root:p.error('HUST requires raw data root')
    from load_checkpoint import load_native
    try:state,key=load_native(a.checkpoint,a.method,a.scenario,a.trust_checkpoint)
    except (ValueError,OSError) as e:p.error(str(e))
    if 'seed' in state and state['seed']!=a.seed:p.error('Checkpoint seed differs')
    import torch
    torch.set_num_threads(a.torch_threads)
    sys.path.insert(0,str(ROOT/'sources/local_er'))
    from global_evaluation import _cohort,_metric_counts
    from importlib import import_module
    data_module=import_module('data_pu' if a.scenario.startswith('pu_') else 'data_hust')
    a.phase='train';a.work_dir.mkdir(parents=True)
    data=data_module.prepare(a,a.work_dir)
    try:
        model=data.make_model(a.seed);model.load_state_dict(state[key],strict=True)
        cohort=_cohort(data,len(data.tasks)-1)
        cm=predict(data,model,cohort,a.device)
        result={'method':a.method,'scenario':a.scenario,'seed':a.seed,
          'partition':'local_validation' if a.scenario.startswith('pu_') else 'strict_fixed_validation',
          'cohort_sha256':cohort['sha256'],'metrics':_metric_counts(cm,cohort['classes'])}
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('x',encoding='utf-8') as out:json.dump(result,out,indent=2,allow_nan=False)
    finally:data.close()
    print(json.dumps({'status':'complete','output':str(a.output)}))
if __name__=='__main__':main()
