#!/usr/bin/env python3
"""Check source provenance and paper-configuration consistency without training."""
import hashlib,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parent

def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf-8-sig'))

def fail(msg):
    raise SystemExit('FAIL: '+msg)
manifest=read('SOURCE_MANIFEST.json')
for row in manifest['files']:
    path=ROOT/row['path']
    if not path.is_file(): fail('missing '+row['path'])
    raw=path.read_bytes()
    if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']: fail('source mismatch '+row['path'])
if len(manifest['files'])!=manifest['source_files']: fail('source count')
main=read('configs/fed_kdsr.json'); selected=read('sources/fed_kdsr/selection/SELECTED.json')
for k in ('lr','momentum','weight_decay'):
    if main['public_optimizer'][k]!=selected['optimizer'][k]: fail('main optimizer '+k)
if selected['candidate_id']!=main['selection']['candidate']: fail('selected candidate')
for method in ('local_er','local_lwf'):
    original=read('sources/'+method+'/EXPERIMENT_CONTRACT.json')
    if read('configs/'+method+'.json')!=original: fail(method+' contract mismatch')
for method in ('local_er','local_lwf'):
    training=read('configs/'+method+'.json')['training']
    if (training['batch_size'],training['epochs_per_round'],training['rounds_per_task'])!=(64,5,50): fail(method+' training scope')
fed=read('configs/federated_baselines.json')['methods']
if set(fed)!={'fedavger','fedclass','refed_cb','fedprok_er_cb'}: fail('baseline methods')
scenarios=read('configs/scenarios.json')
if set(scenarios['scenarios'])!={'pu_standard_cil5','pu_industrial4','hust_scheme1','hust_scheme2'} or scenarios['seeds']!=[42,43,44]: fail('scenario scope')
compiled=0
for path in (ROOT/'sources').rglob('*.py'):
    try: compile(path.read_bytes(),str(path),'exec')
    except (SyntaxError,UnicodeError) as exc: fail('syntax '+str(path.relative_to(ROOT))+': '+str(exc))
    compiled+=1
print('PASS: %d source files match source archive; %d Python files compile; selected configuration and local contracts are consistent.'%(len(manifest['files']),compiled))
print('Scope: static verification; no data loading, training or inference.')
