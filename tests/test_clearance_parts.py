"""Regression for the chassis convex hull filling physical empty space."""
import json
from pathlib import Path
import sys
import unittest
import mujoco
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from ir_openarm.tracking_probe import make_sim,Clearance,set_q,build_case
from ir_openarm.probe_approach import plan_approach


class ClearancePartsTests(unittest.TestCase):
    def test_recorded_false_positive_and_entire_approach(self):
        sim=make_sim()
        q=[[.0112535283,.0329976343,-.0345235355,.1626993269,.1047150344,-.0768673196,.1279850453],
           [-.0135423820,.0356679633,-.0284199286,.0692378134,-.0112535283,.0741969943,-.0230792705]]
        set_q(sim,q);clear=Clearance(sim);parts=clear.body_parts
        old=mujoco.mj_geomDistance(sim.model,sim.data,parts.body,sim.model.geom('openarm_left_ee_base_link_visual').id,.25,None)
        self.assertAlmostEqual(old,.007933686,places=6)
        self.assertAlmostEqual(clear.minimum(),.03655634,places=6)
        before=sim.data.qpos.copy()
        plan=plan_approach(sim,build_case(sim,'check','left','yaw'),clear)
        self.assertGreater(plan['min_clearance_m'],.035)
        np.testing.assert_array_equal(before,sim.data.qpos)

    def test_parts_cover_original_vertices_and_correct_world_transforms(self):
        sim=make_sim();clear=Clearance(sim);parts=clear.body_parts;m=sim.model
        mesh=int(m.geom_dataid[parts.body]);a=m.mesh_vertadr[mesh]
        original=m.mesh_vert[a:a+m.mesh_vertnum[mesh]]
        self.assertEqual(len(parts.parts),40)
        combined=np.concatenate(parts.parts)
        sort=lambda v:v[np.lexsort(v.T)]
        np.testing.assert_array_equal(sort(combined),sort(original))
        clear.minimum()
        for i,vertices in enumerate(parts.parts):
            k=int(parts.model.geom_dataid[i]);a=parts.model.mesh_vertadr[k]
            local=parts.model.mesh_vert[a:a+parts.model.mesh_vertnum[k]]
            actual=local@parts.data.geom_xmat[i].reshape(3,3).T+parts.data.geom_xpos[i]
            expected=vertices@sim.data.geom_xmat[parts.body].reshape(3,3).T+sim.data.geom_xpos[parts.body]
            # Compilation may reorder vertices and rotate the mesh internally.
            np.testing.assert_allclose(actual.min(axis=0),expected.min(axis=0),atol=1e-7)
            np.testing.assert_allclose(actual.max(axis=0),expected.max(axis=0),atol=1e-7)

    def test_true_overlap_is_still_rejected(self):
        sim=make_sim();clear=Clearance(sim);parts=clear.body_parts
        data=mujoco.MjData(sim.model);data.qpos[:]=sim.data.qpos;mujoco.mj_forward(sim.model,data)
        part=parts.parts[20]
        center=part.mean(axis=0)@data.geom_xmat[parts.body].reshape(3,3).T+data.geom_xpos[parts.body]
        # Query-only synthetic collision: place the gripper inside a real part.
        geom=sim.model.geom('openarm_left_ee_base_link_visual').id
        data.geom_xpos[geom]=center
        self.assertLess(clear.minimum(data),.02)

if __name__=='__main__':unittest.main()
