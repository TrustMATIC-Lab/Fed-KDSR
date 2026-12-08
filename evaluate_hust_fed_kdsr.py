#!/usr/bin/env python3
"""Evaluate a trusted HUST Fed-KDSR/ablation final checkpoint on fixed validation.

The worker builds the original model and reuses the native owned-client
validation function. No training is performed.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/'sources/fed_kdsr/native'
LOCAL=ROOT/'sources/local_er'

def validation_entries(validation):
    """Match native validation_map_until: deduplicate within each owner."""
    by_client={c:[] for c in range(4)}
    seen={c:set() for c in range(4)}
    for task in validation:
        for c in range(4):
            for key,label in task[c]:
                pid,row=key
                entry=(str(pid),int(row),int(label))
                if entry not in seen[c]:
                    seen[c].add(entry);by_client[c].append(entry)
    return by_client

def restore_model(engine, cp):
    """Rebuild public model and restore per-client routes and adapters."""
    if int(cp['next_task'])!=6 or int(cp['active_classes'])!=7:
        raise ValueError('Expected a completed six-stage HUST checkpoint')
    states=cp['g4_local_states']
    if {str(k) for k in states}!={'0','1','2','3'}:
        raise ValueError('Expected four client-local model states')
    engine._G4_LOCAL.clear()
    engine._G4_LOCAL.update({int(c):v for c,v in states.items()})
    model=engine.build_model(int(cp['active_classes']))
    model.load_state_dict(cp['global_state'],strict=True)
    adapters={}
    for c in range(4):
        adapters[c]=engine.PrivateRank8(c)
        adapters[c].load_state_dict(cp['private_adapters'][str(c)],strict=True)
    routes={int(k):int(v) for k,v in cp['stable_route'].items()}
    plastic={int(k):int(v) for k,v in cp['plastic_route'].items()}
    if set(routes)!=set(range(4)) or set(plastic)!=set(range(4)):
        raise ValueError('Incomplete client route mapping')
    return model,adapters,plastic,routes

def plain(value):
    if isinstance(value,dict): return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if hasattr(value,'tolist'):return value.tolist()
    return value

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario',required=True,choices=('hust_scheme1','hust_scheme2'))
    p.add_argument('--variant',required=True,choices=('main','herding','no_stable'))
    p.add_argument('--seed',required=True,type=int,choices=(42,43,44))
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--trust-checkpoint',action='store_true')
    p.add_argument('--hust-data-root',required=True)
    p.add_argument('--work-dir',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    if not args.trust_checkpoint:p.error('Use --trust-checkpoint for a trusted native checkpoint')
    if args.work_dir.exists() or args.output.exists():p.error('work-dir and output must be new paths')
    import torch
    try:cp=torch.load(str(args.checkpoint),map_location='cpu',weights_only=False)
    except TypeError:cp=torch.load(str(args.checkpoint),map_location='cpu')
    if args.variant=='no_stable' and any(cp['g4_local_states'][k] for k in cp['g4_local_states']):
        p.error('Checkpoint contains local residuals but no_stable was requested')
    if args.variant!='no_stable' and any(not cp['g4_local_states'][k] for k in cp['g4_local_states']):
        p.error('Checkpoint lacks local residuals')
    args.work_dir.mkdir(parents=True)
    sys.path.insert(0,str(NATIVE))
    from common import verify_release,load_module
    from build_hust import build
    from ablation_hooks import install_hust_variant
    verify_release()
    target=build(args.work_dir/'engine',args.scenario[5:],args.seed)
    sys.path.insert(0,str(target.parent))
    engine=load_module(target,'hust_fed_kdsr_eval')
    install_hust_variant(engine,args.variant)
    from suite_config import optimizer_fingerprint
    with (ROOT / "configs/public_sgd.json").open(encoding="utf-8-sig") as f:
        fingerprint=optimizer_fingerprint(json.load(f))
    expected_version=engine.VERSION+"_V3_"+args.variant+"_"+fingerprint
    if cp.get("version")!=expected_version:
        p.error("Checkpoint identity does not match requested scenario, seed, variant and optimizer")
    model,adapters,plastic,stable=restore_model(engine,cp)
    sys.path.insert(0,str(LOCAL))
    import data_hust
    data=data_hust.prepare(args,args.work_dir/'data')
    try:
        entries=validation_entries(data.validation)
        active=list(range(7));device=torch.device(args.device)
        shared=engine.evaluate_owned_validation(model,data.bank,entries,active,plastic,stable,True,device,256,adapters=None)
        personalized=engine.evaluate_owned_validation(model,data.bank,entries,active,plastic,stable,True,device,256,adapters=adapters)
        out={'scenario':args.scenario,'variant':args.variant,'seed':args.seed,'partition':'strict_fixed_validation',
             'readouts':{'shared':plain(shared),'personalized':plain(personalized)}}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as f:json.dump(out,f,indent=2,allow_nan=False)
    finally:data.close()
    print(json.dumps({'status':'complete','output':str(args.output)}))
if __name__=='__main__':main()

