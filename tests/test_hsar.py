import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'rtp/hsar'))
from hsar_core import normalize_map,component_boxes,question_without_choices
class HSARProtocol(unittest.TestCase):
    def test_constant_map_is_zero(self):
        np.testing.assert_array_equal(normalize_map(np.ones((3,4))),np.zeros((3,4)))
    def test_diagonal_is_one_component(self):
        boxes,n=component_boxes([[1,0,0],[0,1,0],[0,0,0]],.5)
        self.assertEqual(n,1);self.assertEqual(boxes,[[0,0,2,2]])
    def test_component_mass_beats_peak(self):
        boxes,n=component_boxes([[.6,.6,0,1]],.5,top_n=1)
        self.assertEqual(n,2);self.assertEqual(boxes,[[0,0,2,1]])
    def test_choices_not_sent_to_locator(self):
        self.assertEqual(question_without_choices('What color is the bag?\n(A) red\n(B) blue'),'What color is the bag?')
if __name__=='__main__':unittest.main()
