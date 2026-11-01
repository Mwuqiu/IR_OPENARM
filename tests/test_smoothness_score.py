import unittest
import numpy as np
from ir_openarm.cli.autonomous_friction_tune import score


class SmoothnessScoreTests(unittest.TestCase):
    def evaluate(self,stepped=False):
        plan={'phases':[{'joint':j,'name':'positive','start_s':0.,'end_s':4.} for j in range(1,8)]}
        rows=[]
        for t in np.linspace(0,4,401):
            target=.01*t
            actual=.01*(np.floor(t/.4)*.4 if stepped else t)
            rows.append({'time_s':float(t),'arms':{s:{'actual_q_rad':[actual]*7,'reference_q_rad':[target]*7} for s in ('left','right')}})
        return score(rows,plan)

    def test_velocity_metric_detects_steps_despite_small_position_error(self):
        smooth=self.evaluate();stepped=self.evaluate(True)
        self.assertAlmostEqual(smooth['velocity_ripple'],0.)
        self.assertLess(stepped['mean_rms_deg'],.2)
        self.assertGreater(stepped['velocity_ripple'],.5)
        self.assertGreater(stepped['short_stall_fraction'],.2)
