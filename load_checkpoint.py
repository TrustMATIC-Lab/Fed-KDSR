#!/usr/bin/env python3
"""Load paper checkpoints, preserving method-specific state for reconstruction.

Native checkpoint files are Python pickle containers and must come from a
trusted source. This loader does not read signals or evaluate the models.
"""
import argparse
import json
from pathlib import Path

METHODS=('main','herding','no_stable','fedavger','fedclass','refed_cb','fedprok_er_cb','local_er','local_lwf')
SCENARIOS=('pu_standard_cil5','pu_industrial4','hust_scheme1','hust_scheme2')

def load_native(path,method,scenario,trusted=False):
    if not trusted:
        raise ValueError('Native checkpoints require explicit trust before deserialization')
    import torch
    try: state=torch.load(str(path),map_location='cpu',weights_only=False)
    except TypeError: state=torch.load(str(path),map_location='cpu')
    if not isinstance(state,dict): raise ValueError('Expected a checkpoint dictionary')
    is_pu=scenario.startswith('pu_')
    if method in ('local_er','local_lwf'):
        key='client_states'
    elif method in ('main','herding','no_stable'):
        key='shared_model_state' if is_pu else 'global_state'
    elif is_pu:
        key='model_state' if method=='fedavger' and scenario=='pu_standard_cil5' else 'shared_model_state'
    elif method in ('refed_cb','fedprok_er_cb'):
        key='model'
    else:
        key='global_state'
    if key not in state or not isinstance(state[key],dict) or not state[key]:
        raise ValueError('Missing expected model state %s for %s/%s'%(key,method,scenario))
    if method in ('main','herding'):
        local=state.get('g4_local_states')
        if not isinstance(local,dict) or {str(k) for k in local}!={'0','1','2','3'}:
            raise ValueError('Missing client-local path states')
    if method in ('local_er','local_lwf') and {str(k) for k in state[key]}!={'0','1','2','3'}:
        raise ValueError('Expected all four independent client models')
    return state,key

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--method',choices=METHODS,required=True)
    p.add_argument('--scenario',choices=SCENARIOS,required=True)
    p.add_argument('--trust-checkpoint',action='store_true')
    args=p.parse_args()
    try: state,key=load_native(args.checkpoint,args.method,args.scenario,args.trust_checkpoint)
    except (ValueError,OSError) as exc:p.error(str(exc))
    result={'method':args.method,'scenario':args.scenario,'model_state_key':key,
            'model_entries':len(state[key]),'checkpoint_keys':sorted(map(str,state.keys())),
            'has_local_paths':'g4_local_states' in state,
            'has_private_states':('g4_private_states' in state or 'private_adapters' in state),
            'evaluation_performed':False}
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

