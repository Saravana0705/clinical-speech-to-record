import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import run_asr_parakeet_development_v3 as v
class ChunkTests(unittest.TestCase):
    def test_long(self):
        self.assertEqual(v.plan(85824,100),[(0,19000,0,18000),(17000,37000,18000,36000),(35000,55000,36000,54000),(53000,73000,54000,72000),(71000,85824,72000,85824)])
    def test_short(self): self.assertEqual(v.plan(100,100),[(0,100,0,100)])
    def test_exact(self): self.assertEqual(v.plan(18000,100),[(0,18000,0,18000)])
if __name__=='__main__':unittest.main()
