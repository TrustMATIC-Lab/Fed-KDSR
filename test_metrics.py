import unittest
from metrics import metrics,forgetting
class MetricsTest(unittest.TestCase):
 def test_imbalanced(self):
  m=metrics([('a','a',8),('a','b',2),('b','a',1),('b','b',1)],['a','b'])
  self.assertAlmostEqual(m['balanced_accuracy'],.65);self.assertAlmostEqual(m['accuracy'],.75);self.assertEqual(m['min_recall'],.5)
 def test_invalid_missing_class(self):
  with self.assertRaises(ValueError):metrics([('a','a',1)],['a','b'])
 def test_forgetting(self):
  self.assertAlmostEqual(forgetting([[.9],[.8,.7],[.75,.65,.5]]),.1)
if __name__=='__main__':unittest.main()
