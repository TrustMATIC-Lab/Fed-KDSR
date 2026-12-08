import unittest,torch
from evaluate_federated_baseline import predict
class Data:
 num_classes=2
 def batch(self,entries):return torch.tensor([[[float(k)]] for k,y in entries])
class Model(torch.nn.Module):
 def set_active_classes(self,n):self.n=n
 def forward(self,x):
  z=x[:,0,0];return torch.stack((1-z,z),1)
class Test(unittest.TestCase):
 def test_predictions(self):
  c={'classes':[0,1],'entries':[{'key':0,'label':0},{'key':1,'label':1},{'key':1,'label':0}]}
  self.assertEqual(predict(Data(),Model(),c,'cpu'),[[1,1],[0,1]])
if __name__=='__main__':unittest.main()
