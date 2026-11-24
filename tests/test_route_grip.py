import json,math,unittest
from ir_openarm.paths import config_dir
from ir_openarm.vr_gripper import VRGrippers
from ir_openarm.vr_hardware import DualHardwareVR

CAL=json.loads((config_dir()/'vr_grippers_20261124.json').read_text()) if (config_dir()/'vr_grippers_20261124.json').exists() else {
    'schema':1,'arms':{sd:{'side':sd,'open_rad':o,'closed_rad':c,'usb_identity':{'vid':1,'pid':1,'serial_number':'x','location':'y'}}
                       for sd,o,c in (('left',.563,.004),('right',-.150,.384))}}

class RouteGripTests(unittest.TestCase):
    def squeeze(self,side,stop_at):
        g=VRGrippers({},CAL);cal=CAL['arms'][side]
        g.strong={'kp':DualHardwareVR.ROUTE_GRIP['kp'],'kd':DualHardwareVR.ROUTE_GRIP['kd'],'budget':2.5}
        q=stop_at
        g.rows[side]={'angle_rad':q,'velocity_rad_s':0.,'torque_feedback_nm':0.,'feedback_monotonic_s':0.}
        g.targets[side]=q;g.route_goal[side]='closed'
        for _ in range(600):   # 10 s: the jaw is blocked by the object at stop_at
            cmd,row=g.prepare(side,'moving_route',{},1/60,1.)
        _,kp,kd,ref,_,tau=cmd
        return kp*(ref-q)+tau,row['target_rad'],cal

    def test_blocked_close_presses_with_route_budget(self):
        effort,target,cal=self.squeeze('right',.345)      # where the jaw stopped on 2026-11-24
        self.assertGreater(effort,2.4)                      # was 0.74 Nm with the teleop budget
        self.assertLessEqual(effort,2.5+1e-9)
        self.assertGreater(target,cal['closed_rad'])        # aims past the taught close

    def test_squeeze_direction_follows_each_side(self):
        effort,target,cal=self.squeeze('left',.02)          # left closes toward smaller angles
        self.assertLess(effort,-2.4)
        self.assertLess(target,cal['closed_rad'])

    def test_teleop_trigger_still_clamped_to_taught_close(self):
        g=VRGrippers({},CAL);side='right';cal=CAL['arms'][side]
        g.rows[side]={'angle_rad':.345,'velocity_rad_s':0.,'torque_feedback_nm':0.,'feedback_monotonic_s':0.}
        g.targets[side]=.345;g.armed[side]=True
        for _ in range(300):
            cmd,row=g.prepare(side,'vr',{'engaged':True,'trigger_value':0.,'grip_target':0.},1/60,1.)
        self.assertLessEqual(row['target_rad'],cal['closed_rad'])

if __name__=='__main__':unittest.main()
