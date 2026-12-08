import unittest
from evaluate_hust_fed_kdsr import validation_entries,restore_model
class FakeModel:
 def load_state_dict(self,state,strict): self.state=state; assert strict
class Engine:
 def __init__(self):self._G4_LOCAL={}
 def build_model(self,active):self.active=active;return FakeModel()
 def PrivateRank8(self,c):return FakeModel()
class Tests(unittest.TestCase):
 def test_deduplicate_per_client(self):
  row={(c):[] for c in range(4)};row[0]=[(('a',1),2),(('a',1),2)];row[1]=[(('a',1),2)]
  x=validation_entries([row,row]);self.assertEqual(x[0],[('a',1,2)]);self.assertEqual(x[1],[('a',1,2)])
 def test_restore_all_clients(self):
  cp={'next_task':6,'active_classes':7,'g4_local_states':{str(c):{'x':c} for c in range(4)},'global_state':{'w':1},'private_adapters':{str(c):{'p':c} for c in range(4)},'stable_route':{str(c):c for c in range(4)},'plastic_route':{str(c):0 for c in range(4)}}
  e=Engine();m,a,p,s=restore_model(e,cp);self.assertEqual(len(e._G4_LOCAL),4);self.assertEqual(m.state,{'w':1});self.assertEqual(a[2].state,{'p':2});self.assertEqual(s[3],3)
 def test_reject_missing_owner(self):
  cp={'next_task':6,'active_classes':7,'g4_local_states':{}} 
  with self.assertRaises(ValueError):restore_model(Engine(),cp)
if __name__=='__main__':unittest.main()
