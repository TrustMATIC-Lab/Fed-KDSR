import unittest
from summarize import summarize
class SummaryTest(unittest.TestCase):
 def test_mean_and_sample_std(self):
  x=summarize([{'seed':42,'ba':.2},{'seed':43,'ba':.4},{'seed':44,'ba':.6}],'ba')
  self.assertAlmostEqual(x['mean'],.4);self.assertAlmostEqual(x['sample_std'],.2)
 def test_duplicate_seed(self):
  with self.assertRaises(ValueError):summarize([{'seed':42,'ba':.2},{'seed':42,'ba':.4},{'seed':44,'ba':.6}],'ba')
if __name__=='__main__':unittest.main()
