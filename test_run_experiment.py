import importlib.util,json,pathlib,unittest,tempfile,sys
from unittest import mock
ROOT=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('dispatch',ROOT/'run_experiment.py')
dispatch=importlib.util.module_from_spec(spec);spec.loader.exec_module(dispatch)
class TestPlans(unittest.TestCase):
 def args(self,method,scenario,seed=None,phase='train'):
  s=['--method',method,'--scenario',scenario,'--phase',phase,'--profile-dir','/data/pu/profile','--cache-path','/data/pu/cache','--hust-data-root','/data/hust','--output-root','/data/output']
  if seed is not None:s+=['--seed',str(seed)]
  return dispatch.parser().parse_args(s)
 def test_main_all_scenarios_seeds_variants(self):
  conf=json.loads((ROOT/'configs/fed_kdsr.json').read_text(encoding='utf-8-sig'))['public_optimizer']
  opt=json.loads((ROOT/'configs/public_sgd.json').read_text(encoding='utf-8-sig'))
  self.assertEqual(opt,{k:conf[k] for k in ('lr','momentum','weight_decay')})
  for method in ('main','herding','no_stable'):
   for scenario in dispatch.SCENARIOS:
    for seed in (42,43,44):
     for phase in ('preflight','smoke','train'):
      a=self.args(method,scenario,seed,phase);cmd=dispatch.command(a)
      self.assertIn(str(seed),cmd);self.assertEqual(cmd[cmd.index('--variant')+1],method)
      self.assertEqual(cmd[cmd.index('--worker')+1], 'run_pu' if scenario.startswith('pu_') else 'run_hust')
      self.assertEqual('--preflight-only' in cmd,phase=='preflight');self.assertEqual('--smoke-test' in cmd,phase=='smoke')
      self.assertTrue(pathlib.Path(cmd[cmd.index('--optimizer-config')+1]).is_file())
 def test_federated_baselines_run_all_three(self):
  for method in dispatch.FEDERATED:
   for scenario in dispatch.SCENARIOS:
    cmd=dispatch.command(self.args(method,scenario));self.assertEqual(cmd[cmd.index('--method')+1],method);self.assertIn(scenario,cmd)
    with self.assertRaises(ValueError):dispatch.command(self.args(method,scenario,42))
 def test_local_methods_one_seed(self):
  for method in ('local_er',):
   for scenario in dispatch.SCENARIOS:
    for seed in (42,43,44):
     cmd=dispatch.command(self.args(method,scenario,seed));self.assertEqual(cmd[cmd.index('--seed')+1],str(seed));self.assertTrue(pathlib.Path(cmd[2]).is_file())
 def test_lwf_suite_enforces_all_smoke_gate_scope(self):
  for phase in ('smoke','train'):
   args=['--method','local_lwf','--phase',phase,'--profile-dir','/data/pu/profile','--cache-path','/data/pu/cache','--hust-data-root','/data/hust','--output-root','/data/output']
   a=dispatch.parser().parse_args(args);cmd=dispatch.command(a)
   self.assertTrue(cmd[2].endswith('suite_runner.py'));self.assertEqual(cmd[cmd.index('--mode')+1],phase)
   self.assertNotIn('--scenario',cmd);self.assertNotIn('--seed',cmd)
  with self.assertRaises(ValueError):dispatch.command(self.args('local_lwf','pu_standard_cil5',42))
 def test_reject_missing_seed_and_unsupported_all(self):
  with self.assertRaises(ValueError):dispatch.command(self.args('main','hust_scheme1'))
  with self.assertRaises(ValueError):dispatch.command(self.args('main','hust_scheme1',42,'all'))
class TestGates(TestPlans):
 def test_main_gate_rejects_missing_and_mismatched_receipts(self):
  sys.path.insert(0,str(ROOT/'sources/fed_kdsr/native'))
  try:
   import common,suite_config,collect_suite
   with tempfile.TemporaryDirectory() as tmp:
    a=self.args('main','pu_standard_cil5',42,'smoke');a.output_root=tmp
    with mock.patch.object(common,'verify_release',return_value='release-test'):
     with self.assertRaises(RuntimeError):dispatch.validate_main_gates(a)
     base=pathlib.Path(tmp)/'fed_kdsr/main/pu_standard_cil5/seed42'; p=base/'preflight';p.mkdir(parents=True)
     conf=json.loads((ROOT/'configs/public_sgd.json').read_text(encoding='utf-8-sig'))
     ident=dict(scenario='pu_standard_cil5',seed=42,variant='main',phase='preflight',optimizer_fingerprint=suite_config.optimizer_fingerprint(conf),release_sha256='release-test',device='cuda',profile_dir=str(pathlib.Path(a.profile_dir).resolve()),cache_path=str(pathlib.Path(a.cache_path).resolve()))
     (p/'IDENTITY.json').write_text(json.dumps(ident),encoding='utf-8');(p/'PREFLIGHT.json').write_text(json.dumps(dict(status='PASS',scenario='pu_standard_cil5',seed=42,variant='main',public_optimizer=conf,checks=dict(data=True))),encoding='utf-8')
     dispatch.validate_main_gates(a)
     a.phase='train'
     with self.assertRaises(RuntimeError):dispatch.validate_main_gates(a)
     smoke=base/'smoke';smoke.mkdir();ident['phase']='smoke';(smoke/'IDENTITY.json').write_text(json.dumps(ident),encoding='utf-8')
     with mock.patch.object(collect_suite,'validate_job') as validate:
      dispatch.validate_main_gates(a);validate.assert_called_once()
     ident['seed']=43;(smoke/'IDENTITY.json').write_text(json.dumps(ident),encoding='utf-8')
     with self.assertRaises(RuntimeError):dispatch.validate_main_gates(a)
  finally:sys.path.remove(str(ROOT/'sources/fed_kdsr/native'))
if __name__=='__main__':unittest.main()
