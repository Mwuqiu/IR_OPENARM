#!/usr/bin/env python3
"""Quest双臂真机遥操作；单一双CAN控制后端，本地回车确认，不自动运行姿态轨迹。"""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import threading
import time
from zoneinfo import ZoneInfo

from ..paths import config_dir, logs_dir, repo_root as _repo_root, sim_dir as _sim_dir

_PKG = Path(__file__).resolve().parent
from serial.tools import list_ports
from ..ports import resolve_dual_ports
from ..drag_session import GravityDragSession
from ir_openarm.bus import OpenArmBus
from ir_openarm.identification import settings, fingerprint
from ir_openarm.vr_hardware import DualHardwareVR, validate_config
from ir_openarm.vr_tracking_profile import load_tracking_profile,tracking_backend
from ir_openarm.vr_core import DualArmVR
from ir_openarm.vr_server import BrowserBridge, local_ip


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inspect',action='store_true',help='仅只读双臂预检；不启动服务器、不使能')
    p.add_argument('--authorized',action='store_true',help='仅用于用户明确授权免回车启动的会话；保留3秒倒计时')
    p.add_argument('--host',default='0.0.0.0')
    p.add_argument('--port',type=int,default=8451)
    p.add_argument('--config',type=Path,default=config_dir()/'vr_hardware.json')
    tuning=p.add_mutually_exclusive_group()
    tuning.add_argument('--smooth-tracking',action='store_true',help='使用本轮空载验证的60Hz/高阻尼/有界补偿参数')
    tuning.add_argument('--responsive-tracking',action='store_true',help='仅仿真筛选的快速响应候选档；真机须现场验证')
    p.add_argument('--reuse-pairing',action='store_true',help='沿用本机上次配对链接；仍需本地回车授权')
    p.add_argument('--quest-serial',help='USB Quest 的 adb 序号；默认使用唯一连接设备')
    p.add_argument('--grippers',type=Path,help='启用已分别示教的双夹爪，传入teach_vr_grippers.py生成的文件')
    p.add_argument('--no-pose-moves',action='store_true',help='禁用网页“准备姿态/回零”：起始姿态受物理约束（如双臂靠在底盘上）时使用')
    p.add_argument('--route',type=Path,help='示教路径文件（scripts/build_route.py 生成）；启用控制台「执行示教路径」')
    p.add_argument('--route-ignore-lift',action='store_true',help='跳过示教路径的升降高度门槛（升降读数可能因多圈/手动调整偏移；操作者确认物理高度已对）')
    p.add_argument('--lift',type=Path,help='启用升降平台（DM4310 ID1，独立 USB-CAN），传入升降配置；见 config/vr_lift.example.json')
    p.add_argument('--cameras',type=Path,help='三个真实相机的显式采集配置；断流时VR保持')
    p.add_argument('--active-j6',action='store_true',help='本次会话使能并驱动 J6（默认 J6 被动、靠机械限位）；轻载轨迹用，注意 J6 长时间受力会过温')
    p.add_argument('--replay',type=Path,help='载入已录制的回放轨迹文件（config/routes/replay_*.json），启动后可直接点「回放」')
    p.add_argument('--grip-nm',type=float,default=2.5,help='回放/路径闭合夹爪的力矩上限（Nm，默认2.5，最大7=J4310峰值；遥操作扳机仍为0.8）')
    p.add_argument('--replay-strong',action='store_true',help='原样回放使用全力矩增益，夹爪固定 7 Nm（默认普通刚度，夹爪按 --grip-nm）；负载重时用')
    p.add_argument('--grip-squeeze-deg',type=float,default=4.6,help='回放/路径闭合时越过示教闭合点再往里夹的角度（默认4.6°）')
    p.add_argument('--no-mirror',action='store_true',help='不打开真机反馈/已下发目标的只读仿真窗口')
    args=p.parse_args()
    for key in ('config','grippers','cameras','lift','replay'):
        value=getattr(args,key)
        if value is not None:setattr(args,key,value.resolve())
    c=validate_config(json.loads(args.config.read_text()))
    tracking=None
    tracking_path=None
    if args.smooth_tracking:tracking_path=config_dir()/'vr_tracking_tuned.json'
    if args.responsive_tracking:tracking_path=config_dir()/'vr_tracking_responsive_sim.json'
    if tracking_path:c,tracking=load_tracking_profile(c,tracking_path)
    if args.responsive_tracking:
        print('快速响应候选：仅离线仿真验证，尚未经真机验证；须现场空载试验。',flush=True)
    if args.active_j6:
        c['passive_joints']=[i for i in c.get('passive_joints',[]) if i!=6]
        print('本次 J6 使能并跟随轨迹（--active-j6）。',flush=True)
    configs={side:settings(config_dir()/f'gravity_drag_{side}.json') for side in ('left','right')}
    ports=resolve_dual_ports(json.loads((config_dir()/'dual_arm_ports.json').read_text()),list(list_ports.comports()))
    if args.grippers:
        from ir_openarm.vr_gripper import validate_calibration
        c['grippers']=validate_calibration(json.loads(args.grippers.read_text()))
        for side in ('left','right'):
            identity=c['grippers']['arms'][side]['usb_identity']
            if any(identity.get(k)!=ports[side].get(k) for k in ('vid','pid','serial_number','location')):
                raise ValueError(f'{side}: 夹爪示教USB身份不匹配')
    lift_config=lift_port=None
    if args.lift:
        from ir_openarm.vr_lift import validate_lift_config
        from ..ports import resolve_identity_port
        raw=json.loads(args.lift.read_text())
        lift_config=validate_lift_config(raw)
        lift_port=resolve_identity_port('升降',raw['usb_identity'],list(list_ports.comports()),
                                        taken={ports[s]['device'] for s in ('left','right')}|{e['device'] for s in ('left','right') for e in ports[s].get('extra',[])})
    stamp=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    path=logs_dir()/'vr_real'/f'{stamp}_dual_vr.jsonl'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as out, ExitStack() as stack:
        def log(row):
            out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');out.flush()
        log({'kind':'meta','backend':'hardware','inspect_only':args.inspect,'ports':ports,
            'lift':{'port':lift_port,'settings':lift_config} if args.lift else None,
            'config':c,'tracking_profile':tracking,'arm_config':configs,'input_source':'webxr','files':fingerprint([Path(__file__),
                _PKG/'vr_tracking_profile.py',_PKG/'compensated_hardware.py',
                _PKG/'bounded_compensation.py',_PKG/'velocity_feedforward.py',
                *([tracking_path] if tracking_path else []),
                _PKG/'vr_hardware.py',_PKG/'effort_limit.py',_PKG/'vr_gripper.py',_PKG/'gripper_control.py',
                _PKG/'mirror_process.py',_sim_dir()/'hardware_mirror.py',
                _PKG/'vr_core.py',_sim_dir()/'vr.js',_sim_dir()/'vr_panel.js',
                _PKG/'vr_server.py',_sim_dir()/'quest_webxr.py',
                _PKG/'real_cameras.py',_PKG/'commissioning/routing.py',
                _PKG/'commissioning/runtime.py',_PKG/'commissioning/evidence.py',
                *([args.cameras] if args.cameras else []),
                *([args.grippers] if args.grippers else []),Path(__file__).with_name('gravity_drag.py'),args.config,
                config_dir()/'gravity_drag_left.json',config_dir()/'gravity_drag_right.json',
                config_dir()/'joint_ranges.json',config_dir()/'joint_ranges_right.json',
                config_dir()/'joint_calibration.json',config_dir()/'joint_calibration_right.json',
                _sim_dir()/'openarm_v2_teleop.xml',_sim_dir()/'vr_config.json'])})
        def arm_bus(side):
            def one(device):
                return OpenArmBus(device,timeout=.08,retries=2,
                    status_poll_interval_s=tracking['status_poll_interval_s'] if tracking else .002)
            extra=ports[side].get('extra')
            if not extra:return one(ports[side]['device'])
            from ir_openarm.split_bus import SplitBus
            moved={i for part in extra for i in part['ids']}
            print(f"{side}: 电机分在{len(extra)+1}个适配器上："+'；'.join(
                [f"{ports[side]['location']}=ID{sorted(set(range(1,9))-moved)}"]+[f"{part['location']}=ID{part['ids']}" for part in extra]),flush=True)
            return SplitBus([(one(ports[side]['device']),set(range(1,9))-moved)]+[(one(part['device']),part['ids']) for part in extra])
        sessions={side:GravityDragSession(stack.enter_context(arm_bus(side)),configs[side]) for side in ('left','right')}
        kinematics=DualArmVR(_sim_dir()/'vr_config.json',task='teleop',start_at_zero=False)
        backend=tracking_backend(sessions,kinematics,c,log,tracking) if tracking else DualHardwareVR(sessions,kinematics,c,log)
        if args.lift:
            from ir_openarm.vr_lift import VRLift
            lift_bus=stack.enter_context(OpenArmBus(lift_port['device'],timeout=.08,retries=2,
                type_overrides={1:'DM4310'}))
            backend.lift=VRLift(lift_bus,lift_config)
        backend.pose_moves=not args.no_pose_moves
        if args.route:
            backend.load_route(json.loads(args.route.read_text()))
            if args.route_ignore_lift and backend.route is not None:
                backend.route['lift_tol']=float('inf')
                print('已跳过示教路径升降高度门槛（--route-ignore-lift）')
        if args.replay:
            backend.last_recording=json.loads(args.replay.read_text())
            if not backend.last_recording.get('raw'):   # raw replay follows the recorded frames, not the processed path
                try:backend._load_sync_route(backend.last_recording)   # validate now, not at the button press
                except ValueError as exc:print(f'预载轨迹未通过校验（{exc}），不影响启动；可在网页重新录制。',flush=True)
            backend.route=None
            print(f'已载入回放轨迹：{args.replay.name}；保持或重力补偿下点「回放」。',flush=True)
        if not 0.<args.grip_nm<=7.:raise ValueError('--grip-nm 须在 (0, 7] Nm（夹爪 J4310 峰值 7 Nm）')
        if not 0.<=args.grip_squeeze_deg<=15.:raise ValueError('--grip-squeeze-deg 须在 [0, 15]°')
        backend.route_grip_nm=args.grip_nm
        backend.raw_replay_strong=bool(args.replay_strong)
        if args.replay_strong:print('原样回放将使用全力矩（夹爪 7 Nm）；--grip-nm 在回放中不起作用。',flush=True)
        if backend.grippers:backend.grippers.squeeze_rad=math.radians(args.grip_squeeze_deg)
        backend.gravity_fallback=True  # position-guard trips fall back to gravity drag, not disable
        backend.preflight()
        from ir_openarm.mirror_process import model_metadata
        backend.event('mirror_model',**model_metadata(kinematics,c.get('grippers')))
        log({'kind':'joint_mapping','arms':{side:{str(i):{'direction':s.model[i].direction,
            'offset_rad':s.model[i].offset_rad,'limits':[s.model[i].lower_rad,s.model[i].upper_rad]}
            for i in range(1,8)} for side,s in sessions.items()}})
        if args.inspect:
            print(json.dumps({'read_only':True,'ports':ports,'arms':backend.frames},ensure_ascii=False,indent=2))
            print(f'只读预检完成，日志：{path}',flush=True)
            return 0
        mirror=None
        if not args.no_mirror:
            from ir_openarm.mirror_process import MirrorProcess
            try:
                mirror=MirrorProcess(None,path);stack.callback(mirror.close)
                print('已启动只读同步窗口：实体模型=真机反馈，青色轮廓/RGB轴=已下发目标。',flush=True)
            except OSError as exc:
                print(f'同步窗口启动失败：{exc}；可检查窗口日志或使用 --no-mirror。',flush=True)
        runtime=_sim_dir()/'.vr-real-runtime'
        runtime.mkdir(parents=True,exist_ok=True)
        pairing_file=runtime/'pairing_token'
        token=pairing_file.read_text().strip() if args.reuse_pairing and pairing_file.exists() else None
        if token is not None and (len(token)<24 or len(token)>128 or not all(ch.isalnum() or ch in '-_' for ch in token)):
            raise ValueError('本地配对码文件无效')
        bridge=BrowserBridge(args.host,args.port,hardware=True,runtime=runtime,pairing_token=token,require_pairing=False)
        stack.callback(bridge.close)
        cameras=None
        if args.cameras:
            from ir_openarm.real_cameras import RealCameras
            cameras=RealCameras(json.loads(args.cameras.read_text()));stack.callback(cameras.close)
        from ir_openarm.commissioning.runtime import metrology
        from ir_openarm.commissioning.evidence import context as config_context
        telemetry_context=config_context()
        from ir_openarm.commissioning.evidence import sha
        telemetry_context['config/vr_hardware.json']=sha(args.config)
        from ir_openarm.commissioning.routing import route
        camera_status={'configured':False,'backend':'none','ready':False}
        def telemetry():
            state=backend.status();state['metrology']=metrology(backend);state['cameras']=camera_status
            state['server_monotonic_s']=time.monotonic();state['input_owner_connected']=bridge.owner is not None
            state['configuration_context']=telemetry_context
            return state
        bridge.status(telemetry())
        # quest_webxr lives in the repo's sim/ (adb + DevTools helper, not
        # library code); make it importable when running as python -m.
        if str(_sim_dir()) not in sys.path:sys.path.insert(0,str(_sim_dir()))
        from quest_webxr import QuestWebXR
        bridge.input_starter=QuestWebXR(args.port,None,args.quest_serial).start
        bridge.start()
        print(f'真机控制台：https://{local_ip()}:{args.port}/',flush=True)
        print(f'本机：https://127.0.0.1:{args.port}/',flush=True)
        print(f'电脑操作台：https://127.0.0.1:{args.port}/?console=1 （模式操作与Quest手柄输入独立）',flush=True)
        print(f'采样日志：{path}',flush=True)
        if tracking:
            label='快速响应候选档（仅仿真验证）' if args.responsive_tracking else '空载顺滑跟踪档'
            print(f'控制参数：{label}，{c["requested_hz"]:g}Hz，高阻尼＋平滑力矩补偿；关节目标速度上限约{math.degrees(c["target_speed_rad_s"]):.1f}°/秒。',flush=True)
        passive=', '.join(f'J{i}' for i in c.get('passive_joints',[]))
        print('J1–J7双臂真机；'+(f'{passive} 不使能：靠机械限位承力；' if passive else '')+
              ('包含双夹爪ID8。' if args.grippers else '夹爪ID8不使能。')+
              ('已配置真实三相机，断流触发VR保持。' if cameras else '透视操作；未配置机器人相机。'),flush=True)
        if args.lift:
            print(f'升降平台：{lift_port["device"]}。按住任一手柄 B/Y 上升、A/X 下降，松开即停并保持高度；'
                  '姿态过渡/重力拖动/断流时不动。无行程限位，请目视；失能或故障时升降会缓慢下滑。',flush=True)
        print(('本轮已获免回车启动授权。' if args.authorized else '请同时托稳双臂。一次回车确认，')+
              '3秒倒计时后在当前位置渐入保持；不会自动前往准备姿态。',flush=True)
        print('Ctrl+C取消；运行中本地回车退出并双臂失能。',flush=True)
        confirmed,shutdown=threading.Event(),threading.Event()
        if args.authorized:confirmed.set()
        def local_input():
            # Only an explicit Enter exits (and disables). A closed/EOF stdin after
            # the arms are enabled must NOT drop them: stop listening and keep
            # running (Ctrl+C / the web disable button remain). Before enabling,
            # EOF just cancels the start -- nothing is energised yet.
            try:
                if not args.authorized:
                    if input().strip():shutdown.set();return
                    confirmed.set()
                input()
            except EOFError:
                if not confirmed.is_set():shutdown.set()
                return
            shutdown.set()
        threading.Thread(target=local_input,daemon=True).start()
        countdown=None
        last_n=None
        started=False
        ramp_reported=False
        attempted=False
        exit_code=0
        try:
            while not shutdown.is_set():
                tick=time.monotonic()
                stop_packet=bridge.take_hardware_stop()
                if stop_packet is not None:
                    backend.action('disable',stop_packet.get('request_id'),tick)
                packets=bridge.drain()
                if cameras:camera_status=cameras.publish(bridge)
                packets=route(packets,backend.sim.mode,
                              camera_status['ready'] if cameras else None,tick)
                if confirmed.is_set() and countdown is None and not started:
                    countdown=tick+3
                    bridge.drain() # Pre-confirmation browser commands are not replayed.
                    packets=[]
                if countdown is not None and not started:
                    n=max(0,math.ceil(countdown-tick))
                    if n and n!=last_n:print(f'{n}…仍未使能',flush=True);last_n=n
                    if bridge.hardware_stop.is_set() or stop_packet is not None:
                        raise RuntimeError('倒计时收到网页失能，取消启动')
                    if tick>=countdown:
                        backend.authorize()
                        attempted=True
                        backend.enable(tick,interrupt=lambda:bridge.hardware_stop.is_set() or shutdown.is_set())
                        started=True
                        packets=[]
                        tick=time.monotonic()
                        print('双臂已接管当前位置，3秒渐入中，请继续承托。' if backend.enabled else '使能已取消，双臂失能。',flush=True)
                backend.cycle(packets,now=tick,interrupt=lambda:bridge.hardware_stop.is_set() or shutdown.is_set())
                if backend.enabled and not ramp_reported and time.monotonic()-backend.enable_time>=c['ramp_s']:
                    print('渐入完成。先观察保持，再选准备姿态；稳定后选VR，按网页提示静止校准；校准成功后按住内侧握把键跟随，松开保持。',flush=True)
                    ramp_reported=True
                bridge.status(telemetry())
                if backend.fault and not started:
                    print(f'启动取消，尚未使能：{backend.fault}。请检查反馈连接；本次会话退出。',flush=True)
                    exit_code=2
                    break
                if mirror:mirror.check()
                time.sleep(max(0.,1/c['requested_hz']-(time.monotonic()-tick)))
        except KeyboardInterrupt:
            pass
        except (RuntimeError,ValueError) as exc:
            print(f'控制会话终止：{exc}',flush=True)
            exit_code=2
        finally:
            if attempted or backend.enabled:
                backend.disable('local exit')
            bridge.status(telemetry())
            bridge.close()
            log({'kind':'end','enable_attempted':attempted,'disabled_confirmed':backend.disable_confirmed,
                 'fault':backend.fault})
            if attempted and not backend.disable_confirmed:
                raise RuntimeError('未确认双臂失能，请承托并按硬件停止流程处理')
        print(f'退出；双臂失能确认={backend.disable_confirmed}；日志：{path}',flush=True)
    return exit_code


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
