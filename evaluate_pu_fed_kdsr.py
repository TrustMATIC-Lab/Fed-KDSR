#!/usr/bin/env python3
"""PU Fed-KDSR final validation using owner-specific local states."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def make_model(seed,state,variant):
 import torch
 from torch import nn
 import torch.nn.functional as F
 from data_pu import _new_model
 base=_new_model(seed)
 class Residual(nn.Module):
  def __init__(self,rank,bias):
   super().__init__();self.down=nn.Linear(256,rank,bias=bias);self.up=nn.Linear(rank,256,bias=bias)
  def forward(self,x):return x+self.up(F.gelu(self.down(x)))
 class Model(nn.Module):
  def __init__(self):
   super().__init__();self.backbone=base.backbone;self.classifier=base.classifier
   self.stable_slots=nn.ModuleList([Residual(4,False) if variant!='no_stable' else nn.Identity() for _ in range(4)])
  def forward(self,x,slot,adapter=None):
   f=self.backbone(x).flatten(1);f=self.stable_slots[slot](f)
   if adapter is not None:f=adapter(f)
   return self.classifier(f)
 model=Model();model.load_state_dict(state['shared_model_state'],strict=True);model.classifier.set_active(6)
 adapters={}
 for c in range(4):
  ad=Residual(8,True);ad.load_state_dict(state['g4_private_states'][str(c)],strict=True);adapters[c]=ad
 return model,adapters

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scenario',required=True,choices=('pu_standard_cil5','pu_industrial4'));p.add_argument('--variant',required=True,choices=('main','herding','no_stable'));p.add_argument('--seed',required=True,type=int,choices=(42,43,44));p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--trust-checkpoint',action='store_true');p.add_argument('--profile-dir',required=True);p.add_argument('--cache-path',required=True);p.add_argument('--work-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda');a=p.parse_args()
 if not a.trust_checkpoint:p.error('Trusted checkpoint required')
 if a.work_dir.exists() or a.output.exists():p.error('Choose new work and output paths')
 import torch
 try:cp=torch.load(str(a.checkpoint),map_location='cpu',weights_only=False)
 except TypeError:cp=torch.load(str(a.checkpoint),map_location='cpu')
 if cp.get('variant')!=a.variant or cp.get('seed')!=a.seed:p.error('Checkpoint variant or seed differs')
 expected_stage='PU_G4_TCN_V4_%s_%s_'%(a.scenario,a.variant)
 if not str(cp.get('stage','')).startswith(expected_stage):p.error('Checkpoint scenario differs')
 tasks={'pu_standard_cil5':5,'pu_industrial4':4}
 if cp.get('task')!=tasks[a.scenario] or cp.get('active_classes')!=6:p.error('Checkpoint terminal stage mismatch')
 sys.path.insert(0,str(ROOT/'sources/local_er'));import data_pu
 from global_evaluation import _metric_counts
 a.phase='train';a.work_dir.mkdir(parents=True);data=data_pu.prepare(a,a.work_dir)
 try:
  model,adapters=make_model(a.seed,cp,a.variant);model.to(a.device).eval(); cms=[[[0]*6 for _ in range(6)] for _ in range(2)]
  with torch.no_grad():
   for c in range(4):
    state=model.state_dict();state.update(cp['g4_local_states'][str(c)]);model.load_state_dict(state,strict=True)
    slot=int(cp['stable_route'].get(c,cp['stable_route'].get(str(c),c)));adapters[c].to(a.device).eval()
    rows=[entry for task in data.validation for entry in task[c]]
    for i in range(0,len(rows),256):
     batch=rows[i:i+256];x=data.batch(batch).to(a.device)
     for j,adapter in enumerate((None,adapters[c])):
      predictions=model(x,slot,adapter).argmax(1).cpu().tolist()
      for (_,y),yp in zip(batch,predictions):cms[j][int(y)][int(yp)]+=1
  result={'scenario':a.scenario,'seed':a.seed,'variant':a.variant,'partition':'local_validation','readouts':{'shared':_metric_counts(cms[0],list(range(6))),'personalized':_metric_counts(cms[1],list(range(6)))}}
  a.output.parent.mkdir(parents=True,exist_ok=True)
  with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
 finally:data.close()
 print(json.dumps({'status':'complete','output':str(a.output)}))
if __name__=='__main__':main()

