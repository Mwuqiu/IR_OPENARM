'use strict';
const P=OpenArmPanel,$=s=>document.querySelector(s),enter=$('#enter');
const uuid=()=>crypto.randomUUID?crypto.randomUUID():`${Date.now()}-${Math.random().toString(36).slice(2)}`;
let pair=new URLSearchParams(location.hash.slice(1)).get('pair')||'';
try{pair=pair||localStorage.getItem('openarm-pair')||'';}catch(e){}
let ws,telemetry={},receivedAt=0,connected=false,pending=null,session=null,space=null,sessionId=uuid();
let gl=null,layer=null,program=null,screenAnchor=null,lastSent=0,lastResetButton=false,panelLast=0;
function continuous(){return !hardware()&&telemetry.input?.interaction_mode==='continuous';}
let xrMode=null,xrBusy=false,inputSequence=0,referenceEpoch=0;
const observing=typeof location.search==='string'&&new URLSearchParams(location.search).get('observe')==='1';
const inputOnly=typeof location.search==='string'&&new URLSearchParams(location.search).get('input')==='1';
const desktopConsole=typeof location.search==='string'&&new URLSearchParams(location.search).get('console')==='1'||!observing&&!inputOnly&&location.host.endsWith(':8451')&&/Macintosh|Windows NT|X11|Linux x86_64/.test(navigator.userAgent||'')&&!/OculusBrowser|Quest/i.test(navigator.userAgent||'');
let connectionBackend=location.host.endsWith(':8451')?'hardware':'unknown';
function needsPairing(){return (hardware()||connectionBackend==='hardware')&&pairingRequired;}
let pairingRequired=true;   // cleared by /health when the backend opts out
let reconnectTimer=null,reconnectDelay=800,pageLeaving=false,connectionIssue='';
const xrSupport={passthrough:false,simulation:false},viewMode=$('#view-mode');
const lastTrigger={},captured=new Set(),cursors=[],rays=[];
const hardwareCalibration=new P.HardwareCalibration();
let calibrationRequest=null;
let lastVrAction=null,poseFrames=0,lastPoseFrameAt=null,rawHands={},rawHeadValid=false,inputIssue='';
function inputState(){return {xr_active:!!session,visibility:session?.visibilityState||'inactive',pose_frames:poseFrames,
 last_frame_age_ms:lastPoseFrameAt===null?null:performance.now()-lastPoseFrameAt,hands:rawHands,head_valid:rawHeadValid,
 calibration:{stage:hardwareCalibration.stage,message:hardwareCalibration.message,progress:hardwareCalibration.progress}};}
function calibrationText(){return desktopConsole?(telemetry.webxr?.connected?telemetry.webxr.calibration?.message||'等待 Quest 校准状态。':'尚未收到 Quest 采集状态，请点击「启动手柄采集」。'):hardwareCalibration.message;}
const feeds=['left_wrist','chest','right_wrist'].map(name=>({name,image:new Image(),ready:false,valid:false,validUntil:0,fetching:false,texture:null,buffer:null,url:null}));
const panel={name:'controls',image:$('#control-texture'),texture:null,buffer:null};
const vertex='attribute vec3 position;attribute vec2 uv;uniform mat4 projection;uniform mat4 view;varying vec2 texUV;void main(){texUV=uv;gl_Position=projection*view*vec4(position,1.0);}';
const fragment='precision mediump float;varying vec2 texUV;uniform sampler2D screen;void main(){gl_FragColor=texture2D(screen,texUV);}';
const activeModes={enable:'hold',gravity:'gravity',vr:'vr',hold:'hold',ready:'moving_ready',zero:'moving_zero',route:'moving_route',strong:'strong',disable:'disabled'};
function hardware(){return telemetry.control?.backend==='hardware';}
function fresh(){return connected&&receivedAt>0&&performance.now()-receivedAt<1800;}
function can(action){return !observing&&(!desktopConsole||hardware()||['status','hold','vr','ready','stop','disable','reset_task','recalibrate','calibrate_start','calibrate_finish','record','record_stop','replay','jog','goto','strong','gravity','route','route_back'].includes(action))&&fresh()&&(telemetry.control?.allowed_actions||[]).includes(action)&&(!pending||['hold','disable','input_pause','jog','goto','record','record_stop','replay'].includes(action));}
function transmit(value){if(ws?.readyState===WebSocket.OPEN&&ws.bufferedAmount<16384){ws.send(JSON.stringify({session:sessionId,...value}));return true;}return false;}
function sendAction(action,inputStarted=false,extra=null){
 if(action==='exit_xr'){holdIfEnabled();session?.end().catch(e=>{connectionIssue=e.message;renderStatus();});return;}
 if(action==='reconnect'){reconnect();return;}
 if(!can(action))return;
 if(!inputStarted&&hardware()&&desktopConsole&&action==='vr'&&telemetry.webxr?.remote_start_supported&&(!telemetry.webxr.connected||!telemetry.webxr.xr_active)){
  startQuestInput('vr');return;
 }
 const id=uuid();pending={id,time:performance.now()};
 if(hardware()&&!desktopConsole){
  if(action==='vr'){hardwareCalibration.begin();calibrationRequest=id;sessionId=uuid();}
  else if(action!=='status'){hardwareCalibration.reset();calibrationRequest=null;}
 }
 const pkt={action,request_id:id};
 if(extra)Object.assign(pkt,extra);
 if(!transmit(pkt)){
  // ws may have closed during a prompt() dialog; reconnect and retry once
  reconnect();
  setTimeout(()=>{transmit(pkt);renderStatus();},600);
 }else renderStatus();
}
function startQuestInput(next=null){
 if(!desktopConsole||!hardware()||!fresh()||pending||!telemetry.webxr?.remote_start_supported)return;
 const id=uuid();pending={id,time:performance.now(),kind:'start_input',next};inputIssue='';
 transmit({action:'start_input',request_id:id});renderStatus();
}
function send(controllers={},head=null){
 if(observing||desktopConsole)return;
 if(hardware()){
  const wasReady=hardwareCalibration.stage==='ready';
  if(fresh()&&telemetry.control?.mode==='vr')hardwareCalibration.update(controllers,head,performance.now());
  else if(wasReady)hardwareCalibration.interrupt('遥操作反馈中断，已停止跟随。');
  if(!wasReady&&hardwareCalibration.stage==='ready')captured.clear();
  if(wasReady&&hardwareCalibration.stage!=='ready'&&telemetry.control?.mode==='vr')pauseHardwareCalibration();
  ({controllers,head}=hardwareCalibration.packet(controllers));
 }
 transmit({controllers,head,sequence:++inputSequence,sample_time_s:performance.now()/1000,reference_epoch:referenceEpoch,...(hardware()?{input_state:inputState()}:{})});
}
function pauseHardwareCalibration(){
 const message=hardwareCalibration.message;
 if(telemetry.control?.enabled)sendAction('hold');
 hardwareCalibration.interrupt(message.split(' 请重新点击')[0]);calibrationRequest=null;renderStatus();
}
function checkHardwareCalibration(){
 if(!hardware()||desktopConsole||observing)return;
 const action=telemetry.control?.last_action;
 if(action?.action==='vr'&&action.ok&&telemetry.control?.mode==='vr'&&action.id!==lastVrAction){
  lastVrAction=action.id;hardwareCalibration.begin();calibrationRequest=action.id;sessionId=uuid();
 }
 if(calibrationRequest&&telemetry.control?.last_action?.id===calibrationRequest){
  if(telemetry.control.last_action.ok&&telemetry.control.mode==='vr'){
   hardwareCalibration.stage='sampling';
   hardwareCalibration.message='位置校准：面向机器人，双手放在身前；内侧握把键和扳机不要按，静止约1秒。';
  }else hardwareCalibration.reset('未进入遥操作：'+telemetry.control.last_action.message);
  calibrationRequest=null;
 }
 if(telemetry.control?.mode!=='vr'&&['sampling','ready'].includes(hardwareCalibration.stage))hardwareCalibration.reset('当前为保持或姿态运动；进入VR遥操作后重新校准。');
 if(hardwareCalibration.stage==='sampling'&&!session)hardwareCalibration.message='未启动 XR 采集：请在电脑点击「启动手柄采集」，当前没有手柄位姿帧。';
 else if(hardwareCalibration.stage==='sampling'&&session.visibilityState!=='visible')hardwareCalibration.message='Quest 采集已暂停（'+session.visibilityState+'）：请退出系统菜单并恢复应用前台。';
 else if(hardwareCalibration.stage==='sampling'&&hardwareCalibration.lastTime===null)hardwareCalibration.message='XR 已启动，等待左右手柄的有效位姿；请拿起两只手柄。';
 if(hardwareCalibration.stage==='ready'&&(!fresh()||hardwareCalibration.lastTime!==null&&performance.now()-hardwareCalibration.lastTime>250)){
  hardwareCalibration.interrupt('遥操作或追踪中断，已停止跟随。');pauseHardwareCalibration();
 }
}
// Edge only: a button held at entry/reconnect/tracking recovery cannot execute.
function resetTask(){if(telemetry.task)sendAction('reset_task');}
// ---- Lift: hold a button / key to move, release to stop. The page repeats the request
// every 80 ms; the backend deadman (0.3 s) stops and holds if the repeats ever cease.
var liftState={dir:null,timer:null};
function canLift(){return !observing&&hardware()&&fresh()&&(telemetry.control?.allowed_actions||[]).includes('lift_up');}
function liftTick(){
 liftState.timer=null;
 if(!liftState.dir)return;
 if(!canLift()){liftStop();return;}
 transmit({action:liftState.dir==='up'?'lift_up':'lift_down'});
 liftState.timer=setTimeout(liftTick,80);
}
function liftStart(dir){
 if(!canLift()||liftState.dir===dir)return;
 if(liftState.timer!==null){clearTimeout(liftState.timer);liftState.timer=null;}
 liftState.dir=dir;liftTick();renderLift();
}
function liftStop(){
 const moving=liftState.dir!==null;
 liftState.dir=null;
 if(liftState.timer!==null){clearTimeout(liftState.timer);liftState.timer=null;}
 if(moving)transmit({action:'lift_stop'});
 renderLift();
}
function renderLift(){
 const l=telemetry.lift||{},show=hardware()&&!observing&&!!l.configured,ok=canLift(),dir=liftState?.dir;
 $('#lift-panel').hidden=!show;
 for(const id of ['#lift-up','#lift-down','#lift-stop'])$(id).disabled=!ok;
 $('#lift-up').classList.toggle('active',dir==='up');
 $('#lift-down').classList.toggle('active',dir==='down');
 let text='';
 if(!l.configured)text='';
 else if(!l.enabled)text='升降未使能：先点「使能并保持」；失能时平台不自锁，会缓慢下滑。';
 else if(!ok)text='当前模式或正在运动，升降已锁定（需在位置保持 / VR / 全力矩模式且双臂不在运动中），当前高度保持。';
 else text=(l.message||'升降保持')+(typeof l.travel_deg==='number'?` · 本次累计行程 ${l.travel_deg.toFixed(0)}°（电机角，上升为正）`:'')+(typeof l.torque_nm==='number'?` · 力矩 ${l.torque_nm.toFixed(1)} Nm`:'');
 $('#lift-status').textContent=text;
}
for(const [id,dir] of [['#lift-up','up'],['#lift-down','down']]){
 const b=$(id);
 b.onpointerdown=e=>{e.preventDefault?.();try{b.setPointerCapture?.(e.pointerId);}catch(_){}liftStart(dir);};
 b.onpointerup=b.onpointercancel=b.onlostpointercapture=()=>liftStop();
 b.oncontextmenu=e=>{e.preventDefault?.();return false;};
}
$('#lift-stop').onclick=()=>liftStop();
const liftKey=e=>({ArrowUp:'up',KeyW:'up',ArrowDown:'down',KeyS:'down'})[e.code]||null;
document.addEventListener?.('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey||/^(INPUT|TEXTAREA|SELECT)$/.test(e.target?.tagName||''))return;
 if(e.code==='Space'&&liftState.dir){e.preventDefault();liftStop();return;}
 const dir=liftKey(e);
 if(dir&&canLift()){e.preventDefault();liftStart(dir);}
});
document.addEventListener?.('keyup',e=>{const dir=liftKey(e);if(dir&&liftState.dir===dir)liftStop();});
window.addEventListener?.('blur',()=>liftStop());
document.addEventListener?.('visibilitychange',()=>{if(document.hidden)liftStop();});
for(const a of P.actions){
 const button=document.createElement('button');button.className='control'+(a.id==='disable'?' danger':'');button.id='action-'+a.id;
 button.innerHTML=`<span class="icon">${a.icon}</span><strong>${a.title}</strong><small>${a.hint}</small>`;
 button.onclick=()=>{
  if(a.prompt){
   if(a.id==='jog'){
    const input=prompt('微调关节（格式：j1 15 或 j1 15 j4 -10）：');
    if(!input)return;
    const parts=input.trim().split(/\s+/);const jog={};
    for(let i=0;i<parts.length-1;i+=2)jog[parts[i]]=parseFloat(parts[i+1]);
    if(!Object.keys(jog).length)return;
    sendAction('jog',false,{jog});
   }else if(a.id==='goto'){
    const input=prompt('目标姿态（格式：left j1 -24.8 j4 78 right j1 30.3 j4 71）：');
    if(!input)return;
    const parts=input.trim().split(/\s+/);const target={left:{},right:{}};
    let side='left';
    for(let i=0;i<parts.length;i++){
     if(parts[i]==='left'||parts[i]==='right'){side=parts[i];continue;}
     if(i+1<parts.length&&parts[i].match(/^j\d$/i)){target[side][parts[i]]=parseFloat(parts[i+1]);i++;}
    }
    sendAction('goto',false,{jog:target});
   }
  }else sendAction(a.id);
 };$('#controls').append(button);
}
function renderStatus(){
 checkHardwareCalibration();
 const c=telemetry.control||{},isFresh=fresh();
 const inputResult=telemetry.webxr?.start_result;
 if(pending?.kind==='start_input'&&inputResult?.id===pending.id&&!inputResult.pending){
  const next=pending.next;pending=null;
  if(!inputResult.ok)inputIssue=inputResult.message;
  else if(next){sendAction(next,true);return;}
 }
 if(pending&&c.last_action?.id===pending.id)pending=null;
 if(pending&&performance.now()-pending.time>(pending.kind==='start_input'?25000:3500)){
  if(pending.kind==='start_input')inputIssue='Quest 采集启动超时，请检查 USB 连接和头显应用。';
  pending=null;
 }
 if(calibrationRequest&&!pending){hardwareCalibration.interrupt('遥操作确认超时。');calibrationRequest=null;}
 const calibration=telemetry.input?.calibration;
 $('#heading-calibration').hidden=!calibration||hardware()||observing||continuous();
 $('#hardware-calibration').hidden=!hardware()||observing;
 $('#hardware-calibration-status').textContent=calibrationText();
 $('#input-start').hidden=!hardware()||!desktopConsole;
 $('#input-start').disabled=!isFresh||!!pending||!telemetry.webxr?.remote_start_supported;
 const source=desktopConsole||observing?telemetry.webxr:inputState(),age=source?.last_frame_age_ms;
 const tracked=source?.connected!==false&&age!==null&&age!==undefined&&age<300;
 $('#input-diagnostics').hidden=!hardware();
 $('#input-diagnostics').textContent=inputIssue||(pending?.kind==='start_input'?'正在通过 USB 启动 Quest 手柄采集…':!source?.xr_active?'XR 未启动 · 手柄位姿帧为零，请点击「启动手柄采集」。':source.visibility!=='visible'?'XR 暂停：'+source.visibility+' · 等待恢复前台追踪。':`XR 已启动 · 位姿帧 ${source.pose_frames||0} · 左 ${tracked&&source.hands?.left?'有效':'未追踪'} / 右 ${tracked&&source.hands?.right?'有效':'未追踪'} · ${age==null?'等待首帧':Math.round(age)+'ms 前更新'}`);
 $('#calibrate-start').disabled=!can('calibrate_start');
 $('#calibrate-start').textContent='① 记录起点';
 $('#calibrate-finish').disabled=!can('calibrate_finish')||!['move_forward','candidate'].includes(calibration?.stage);
 $('#calibrate-finish').textContent='② 确认前方';
 $('#calibration-status').textContent=calibration?.aligned?'朝向已对齐并锁定。选择 VR 遥操作，再松握接管；重新进入 XR 或重定位后需重做。':calibration?.stage==='move_forward'?'保持两侧握把松开，右手水平向前移动15–20厘米并停住，再点“确认前方”。':'尚未对齐，禁止遥操作。两侧握把松开，右手放在身前，再点“记录起点”。';
 $('#operation-help').textContent=continuous()?'开始时松握静止自动校准 · 握把按住持续跟随 / 松开保持 · 扳机扣下闭合、松开张开 · A/B/X/Y 无动作':'握把：对应臂跟随 / 松开保持 · 扳机：逐渐张开夹爪';
 $('#connection').textContent=isFresh?'● 已连接':connected?'反馈超时':'未连接';$('#connection').classList.toggle('online',isFresh);
 $('#scene-label').textContent=hardware()?'双臂真机 / 实测关节反馈':telemetry.scene==='pick-place'?'任务二 / 桌面取放':'任务一 / 双臂遥操作 · 空场景';
 $('#backend-label').textContent=isFresh?(hardware()?'真机已连接 · J1–J7':'仅仿真 · 真机未接入'):'等待后端确认';
 const passiveNote=hardware()&&(c.passive_joints||[]).length?'J6 不使能：靠机械限位承力。 ':'';
 $('#backend-note').textContent=hardware()?(passiveNote+'控制本后端连接的双臂真机；'+(telemetry.lift?.configured?'升降：按住任一手柄 B/Y 上升、A/X 下降，松开即停并保持；':'')+(c.gripper_enabled?'双夹爪已使能：扣哪侧扳机，哪侧打开；松开闭合，无需按住握把键。':'夹爪保持失能。')+'重力拖动限位只警告；VR/姿态运动检查范围。网页失能会停止两侧电机输出，手臂会失去支撑。回零不会重设编码器。'):'重力补偿保留阻尼、不锁位置。失能移除仿真主动支撑。回零不会重设编码器。';
 const realVideo=hardware()&&telemetry.cameras?.backend==='real'&&telemetry.cameras?.configured;
 const option=viewMode.querySelector('option[value="simulation"]'),blocked=hardware()&&!realVideo;
 const label=realVideo?'真实三相机 · 沉浸 VR':'仿真三屏 · 沉浸 VR';
 // Replacing option text on every telemetry response dismisses native Quest menus.
 if(option.disabled!==blocked)option.disabled=blocked;
 if(option.textContent!==label)option.textContent=label;
 updateDirectEntry();
 if(hardware()&&!realVideo&&viewMode.value!=='passthrough'){viewMode.value='passthrough';updateView();}
 $('#mode-label').textContent=isFresh?(continuous()&&c.mode==='vr'?'持续跟随 · 握把接管':P.modes[c.mode]||'等待反馈'):'等待反馈';
 $('#enabled-label').textContent=isFresh?(c.enabled?'已使能':hardware()&&!c.disabled_confirmed?'失能未确认':'已失能'):'—';$('#enabled-label').classList.toggle('good',isFresh&&c.enabled);
 $('#gravity-label').textContent=isFresh?(c.gravity_enabled?'已开启 · 模型前馈':hardware()&&!c.disabled_confirmed?'未确认':'已关闭'):'—';
 $('#clutch-label').textContent=isFresh?['left','right'].map(s=>(s==='left'?'左 ':'右 ')+(telemetry[s]?.tracking_pause?'暂停·有支撑':telemetry[s]?.engaged?'跟随':'松开')).join(' / '):'等待输入';
 for(const side of ['left','right'])$('#joints-'+side).textContent=(telemetry[side]?.joint_deg||Array(7).fill('—')).map((q,i)=>`J${i+1} ${q}°`).join('　');
 $('#task-help').hidden=!telemetry.task;
 if(continuous()&&telemetry.task)$('#task-help').textContent='抓方块：张开夹爪，对准方块两侧后逐渐扣扳机；两指接触后辅助夹持。移动到篮子上方，松扳机释放。电脑 C 重新校准、R 重置方块；A/B/X/Y 无动作。';
 for(const a of P.actions){const b=$('#action-'+a.id);b.disabled=!can(a.id);b.hidden=a.id==='reset_task'&&!telemetry.task||a.id==='route'&&!(hardware()&&telemetry.control?.route_available)||a.id==='strong'&&!hardware()||continuous()&&['ready','zero','gravity','disable'].includes(a.id);b.classList.toggle('active',isFresh&&activeModes[a.id]===c.mode&&a.id!=='enable');}
 if(continuous()){$('#action-vr').querySelector('strong').textContent='恢复跟随';$('#action-vr').querySelector('small').textContent='先松开握把，再握住接管';}
 let message='选择控制模式。握把控制对应臂，松开保持；头显内可直接点击下方控制面板。';
 if(!isFresh)message=(connectionIssue||'等待服务端状态，控制按钮暂不可用。')+' 断连时后端停止跟随并保持；重连不会自动恢复遥操作。';
 else if(c.fault)message='真机故障已锁定：'+c.fault+'。请承托并在本地检查，网页不能解除故障。';
 else if(c.motion_inhibit)message=c.enabled?(c.mode==='gravity'?'姿态未到位，运动已锁定；当前为重力拖动。请承托并检查。':c.motion_inhibit.message):'姿态未到位，运动已锁定；当前已失能，没有主动支撑。请承托并检查。';
 else if(hardware()&&!c.local_authorized)message='真机尚未授权：请先在本地终端托稳双臂、回车确认并等待倒计时。';
 else if(pending)message='指令已发送，等待服务端确认…';
 else if(c.last_action?.ok===false)message=c.last_action.message;
 else if(telemetry.startup?.active)message=`${P.modes[c.mode]} · 剩余约 ${telemetry.startup.remaining_s} 秒。可随时保持或失能。`;
 else if(c.mode==='disabled')message=hardware()?(c.disabled_confirmed?'已回读确认双臂失能；没有主动支撑，夹爪未使能。':'尚未确认双臂失能，请承托并检查本地终端。'):'双臂与夹爪输出已清零，当前没有主动支撑。恢复操作请先选择“使能并保持”。';
 else if(c.mode==='gravity')message='重力补偿 + 阻尼已开启，关节不再锁定原位置。选择“保持”可锁住当前位置。';
 else if(c.mode==='strong'&&c.strong)message=`全力矩保持：第 ${c.strong.stage}/${c.strong.stages-1} 档${c.strong.locked?'（检测到震荡，已退档并锁定）':''}${c.strong.remaining_s!=null?`，满档剩余约 ${Math.ceil(c.strong.remaining_s)} 秒后自动退回普通保持`:''}。选择其他模式退出。`;




 else if(continuous()&&!calibration?.aligned)message=calibration?.message||'首次自动校准：双手等高自然分开，松握并静止约1秒。无需按 X/Y。';
 else if(continuous()&&c.mode==='vr')message='朝向已锁定，握把按住持续跟随、松开保持。目标在夹爪中心；握把接管后，先松扳机，再扣下闭合、松开张开。A/B/X/Y 无动作，状态看仿真窗口角落。';
 else if(continuous()&&c.mode==='hold')message=telemetry.continuous?.notice||'双臂保持；恢复追踪后松握再接管。';
 else if(hardware()&&c.mode==='vr')message=['left','right'].flatMap(s=>[telemetry[s]?.tracking_pause?.message,telemetry[s]?.orientation_limited_deg!=null?`姿态受限：腕部到限位，位置继续跟随（姿态偏差 ${telemetry[s].orientation_limited_deg}°）`:null,telemetry.grippers?.[s]?.pause?.message].filter(Boolean).map(m=>(s==='left'?'左侧：':'右侧：')+m)).join('；')||calibrationText();
 else if(c.mode==='vr')message='VR 遥操作已就绪：按住手柄内侧握把键，对应臂跟随；松开保持。';
 else if(telemetry.task)message='桌面取放任务已就绪。方块稳定落入篮内后显示成功；此场景禁止回零。';
 if(hardware()&&c.enabled&&telemetry.lift?.configured&&['up','down','stalled'].includes(telemetry.lift.state))message+=' · '+telemetry.lift.message;
 if(hardware()&&c.enabled&&c.effort_warnings?.length)message+=' · 软件力矩限幅/反馈超预算，继续输出：'+c.effort_warnings.map(w=>(w.side==='left'?'左':'右')+'J'+w.motor+' '+w.duration_s.toFixed(1)+'秒').join('，')+'。请观察是否打滑或下移；可手动保持或失能。';
 renderLift();$('#status').textContent=message;$('#status').classList.toggle('error',isFresh&&(!!c.fault||!!c.motion_inhibit||c.last_action?.ok===false));
 $('#motion-state').textContent=telemetry.task?`取放状态 / ${telemetry.task.state}`:isFresh?`关节峰值速度　左 ${telemetry.left?.max_speed_deg_s||0}°/s　右 ${telemetry.right?.max_speed_deg_s||0}°/s`:'等待仿真画面';
}
function connect(){
 if(pageLeaving||ws&&(ws.readyState===WebSocket.OPEN||ws.readyState===WebSocket.CONNECTING))return;
 if(reconnectTimer!==null){clearTimeout(reconnectTimer);reconnectTimer=null;}
 const socket=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/${observing?'observe':desktopConsole?'console':'ws'}${pair?'?pair='+encodeURIComponent(pair):''}`);ws=socket;
 socket.onopen=()=>{if(ws!==socket)return;hardwareCalibration.reset();calibrationRequest=null;connected=true;receivedAt=0;pending=null;sessionId=uuid();transmit({action:'status'});renderStatus();};
 socket.onmessage=e=>{if(ws!==socket)return;const first=receivedAt===0,wasHardware=hardware(),wasInteraction=telemetry.input?.interaction_mode;telemetry=JSON.parse(e.data);if(first)lastVrAction=telemetry.control?.last_action?.id||null;connectionBackend=telemetry.control?.backend||connectionBackend;receivedAt=performance.now();connectionIssue='';reconnectDelay=800;$('#pair-form').hidden=true;renderStatus();if(wasHardware!==hardware()||wasInteraction!==telemetry.input?.interaction_mode)updateView();};
 socket.onclose=e=>{if(ws!==socket)return;connected=false;pending=null;$('#pair-form').hidden=!needsPairing()||e.code===1008;connectionIssue=e.code===1008?'另一个浏览器占用了控制连接，请关闭那个页面。':needsPairing()?'真机连接中断：请检查配对码、网络及本地服务。':'连接中断，正在重连。请检查 USB 连接及仿真窗口是否仍打开；仿真无需密码。';renderStatus();
  if(!pageLeaving&&reconnectTimer===null){reconnectTimer=setTimeout(()=>{reconnectTimer=null;connect();},reconnectDelay);reconnectDelay=Math.min(5000,reconnectDelay*2);}
 };
 socket.onerror=()=>{if(ws!==socket)return;connected=false;$('#pair-form').hidden=!needsPairing();connectionIssue=needsPairing()?'连接失败：请检查 6 位配对码、网络和本地服务是否运行。':'连接失败：请检查 USB、网页证书和仿真服务；仿真无需密码。';renderStatus();};
}
function reconnect(){
 holdIfEnabled();const old=ws;ws=null;connected=false;receivedAt=0;pending=null;old?.close();connect();renderStatus();
}
$('#reconnect').onclick=reconnect;
$('#input-start').onclick=()=>startQuestInput();
$('#calibrate-start').onclick=()=>sendAction('calibrate_start');
$('#calibrate-finish').onclick=()=>sendAction('calibrate_finish');
$('#pair-form').onsubmit=async e=>{
 e.preventDefault();const code=$('#pair-code').value.trim();
 if(!/^\d{6}$/.test(code)){$('#pair-message').textContent='请输入 6 位数字。';return;}
 try{
  const result=await fetch('/pair-check?pair='+encodeURIComponent(code),{cache:'no-store'});
  if(!result.ok){$('#pair-message').textContent='配对码不正确，请查看本地终端。';return;}
  pair=code;try{localStorage.setItem('openarm-pair',pair);}catch(e){}
  $('#pair-message').textContent='配对成功，正在连接…';reconnect();
 }catch(e){$('#pair-message').textContent='无法连接本地服务，请检查网络和终端。';}
};
function poseOf(p){const t=p.transform;return {position:[t.position.x,t.position.y,t.position.z],quaternion:[t.orientation.x,t.orientation.y,t.orientation.z,t.orientation.w]};}
function shader(type,source){const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;}
function world(x,y,z){const c=Math.cos(screenAnchor.yaw),s=Math.sin(screenAnchor.yaw);return [screenAnchor.x+c*x+s*z,screenAnchor.y+y,screenAnchor.z-s*x+c*z];}
function makeTexture(feed){
 feed.texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,feed.texture);
 for(const key of ['TEXTURE_MIN_FILTER','TEXTURE_MAG_FILTER'])gl.texParameteri(gl.TEXTURE_2D,gl[key],gl.LINEAR);
 for(const key of ['TEXTURE_WRAP_S','TEXTURE_WRAP_T'])gl.texParameteri(gl.TEXTURE_2D,gl[key],gl.CLAMP_TO_EDGE);
 gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([140,229,195,255]));
 feed.buffer=gl.createBuffer();
}
function setQuad(feed,cx,cy,cz,width,height,angle=0){
 const point=(x,y,u,v)=>[...world(cx+Math.cos(angle)*x,cy+y,cz+Math.sin(angle)*x),u,v];
 const bl=point(-width/2,-height/2,0,1),br=point(width/2,-height/2,1,1),tl=point(-width/2,height/2,0,0),tr=point(width/2,height/2,1,0);
 gl.bindBuffer(gl.ARRAY_BUFFER,feed.buffer);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([...bl,...br,...tl,...tl,...br,...tr]),gl.STATIC_DRAW);
}
function setupScreen(){
 program=gl.createProgram();gl.attachShader(program,shader(gl.VERTEX_SHADER,vertex));gl.attachShader(program,shader(gl.FRAGMENT_SHADER,fragment));gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 for(const [i,feed] of feeds.entries()){
  const angle=(i-1)*.74,width=i===1?1.65:1.18;makeTexture(feed);
  setQuad(feed,Math.sin(angle)*1.9,0,-Math.cos(angle)*1.9,width,width*.75,angle);feed.ready=feed.image.complete&&feed.image.naturalWidth>0;
 }
 makeTexture(panel);setQuad(panel,P.spec.x,P.spec.y,P.spec.z,P.spec.width,P.spec.height);
 for(let i=0;i<2;i++){const ray={hidden:true,line:true};makeTexture(ray);rays.push(ray);}
}
function disposeScreens(){
 if(!gl)return;
 for(const feed of [...feeds,panel,...rays]){if(feed.texture)gl.deleteTexture(feed.texture);if(feed.buffer)gl.deleteBuffer(feed.buffer);feed.texture=null;feed.buffer=null;}
 rays.length=0;if(program)gl.deleteProgram(program);program=null;
}
function draw(view){
 gl.useProgram(program);const p=gl.getAttribLocation(program,'position'),u=gl.getAttribLocation(program,'uv');gl.enableVertexAttribArray(p);gl.enableVertexAttribArray(u);
 gl.uniformMatrix4fv(gl.getUniformLocation(program,'projection'),false,view.projectionMatrix);gl.uniformMatrix4fv(gl.getUniformLocation(program,'view'),false,view.transform.inverse.matrix);
 gl.activeTexture(gl.TEXTURE0);gl.uniform1i(gl.getUniformLocation(program,'screen'),0);
 for(const feed of [...(xrMode==='passthrough'?[]:feeds),panel,...rays]){
  if(feed.hidden||(feeds.includes(feed)&&(!feed.valid||performance.now()>feed.validUntil)))continue;
  gl.bindBuffer(gl.ARRAY_BUFFER,feed.buffer);gl.vertexAttribPointer(p,3,gl.FLOAT,false,20,0);gl.vertexAttribPointer(u,2,gl.FLOAT,false,20,12);gl.bindTexture(gl.TEXTURE_2D,feed.texture);
  gl.drawArrays(feed.line?gl.LINES:gl.TRIANGLES,0,feed.line?2:6);
 }
}
function drawPanel(){
 const canvas=panel.image,ctx=canvas.getContext('2d'),c=telemetry.control||{};
 ctx.fillStyle='#101925';ctx.fillRect(0,0,1600,620);ctx.fillStyle='#8ce5c3';ctx.font='500 27px system-ui';ctx.fillText('OPENARM / 双臂控制台 · '+(hardware()?'双臂真机':'仅仿真'),30,50,920);
 const passiveNote=hardware()&&(c.passive_joints||[]).length?'J6 不使能：靠机械限位承力。 ':'';
 const calibrationActive=hardware()&&c.mode==='vr'&&['waiting','sampling','ready'].includes(hardwareCalibration.stage);
 ctx.fillStyle='#eef5f8';ctx.font='500 34px system-ui';ctx.fillText(`${fresh()?(calibrationActive?(hardwareCalibration.stage==='ready'?'校准成功 · 握把接管':'位置校准中'):(P.modes[c.mode]||'等待反馈')):'连接中断'}  |  ${fresh()?(c.enabled?'已使能':'已失能'):'无实时状态'}`,30,104);
 for(const a of P.localActions){ctx.fillStyle='#294858';ctx.fillRect(a.x,a.y,a.w,a.h);ctx.fillStyle='#ffffff';ctx.font='27px system-ui';ctx.fillText(a.title,a.x+20,a.y+43);}
 ctx.fillStyle='#94a5b8';ctx.font='22px system-ui';ctx.fillText('指向按钮，扣扳机选择；操作面板时机械臂暂停手柄跟随',810,100);
 for(const [i,a] of P.actions.entries()){
  const r=P.rect(i);if(a.id==='reset_task'&&!telemetry.task)continue;
  const allowed=can(a.id),active=activeModes[a.id]===c.mode,hover=cursors.some(p=>P.buttonAt(p.u,p.v)===a.id);
  ctx.fillStyle=a.id==='disable'?'#382026':active?'#214738':hover&&allowed?'#253b4a':'#1b2837';ctx.fillRect(r.x,r.y,r.w,r.h);
  ctx.strokeStyle=hover&&allowed?'#8ce5c3':active?'#65b294':'#33475a';ctx.lineWidth=hover?4:2;ctx.strokeRect(r.x,r.y,r.w,r.h);
  ctx.globalAlpha=allowed?1:.35;ctx.fillStyle=a.id==='disable'?'#ffaaa5':'#eef5f8';ctx.font='500 31px system-ui';ctx.fillText(a.title,r.x+22,r.y+59);
  ctx.fillStyle='#b4c3d1';ctx.font='21px system-ui';const hint=a.id==='zero'&&telemetry.task?'桌面任务中不可用':a.hint;ctx.fillText(hint,r.x+22,r.y+108);ctx.globalAlpha=1;
 }
 ctx.fillStyle='#b4c3d1';ctx.font='23px system-ui';
 const note=!fresh()?(connectionIssue||'连接中断，可选择重新连接或退出沉浸式'):c.fault?'故障已锁定，请承托并检查本地终端':c.motion_inhibit?(c.enabled?(c.mode==='gravity'?'姿态未到位，运动锁定；当前重力拖动，请承托并检查。':c.motion_inhibit.message):'姿态未到位，运动锁定；当前已失能，没有主动支撑。'):pending?'等待服务端确认…':telemetry.startup?.active?`平滑运动中 · 剩余约 ${telemetry.startup.remaining_s} 秒`:c.last_action?.ok===false?c.last_action.message:passiveNote+'失能会失去支撑。松开握把、离开面板，再接管遥操作。';
 ctx.fillText(hardware()&&fresh()&&!c.fault&&!c.motion_inhibit&&!pending&&!telemetry.startup?.active&&c.last_action?.ok!==false?passiveNote+hardwareCalibration.message:note,30,567,1520);
 if(calibrationActive&&hardwareCalibration.stage==='sampling'){ctx.fillStyle='#8ce5c3';ctx.fillRect(30,590,1520*hardwareCalibration.progress,8);}
 for(const cursor of cursors){ctx.beginPath();ctx.arc(cursor.u*1600,cursor.v*620,10,0,Math.PI*2);ctx.fillStyle='#fff';ctx.fill();ctx.strokeStyle='#76e8c0';ctx.lineWidth=4;ctx.stroke();}
 if(gl&&panel.texture){gl.bindTexture(gl.TEXTURE_2D,panel.texture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,canvas);}
}
function onFrame(t,frame){
 if(!session)return;session.requestAnimationFrame(onFrame);
 const viewer=frame.getViewerPose(space),controllers={};cursors.length=0;for(const ray of rays)ray.hidden=true;
 if(viewer&&!program&&!inputOnly){const m=viewer.transform.matrix;screenAnchor={x:m[12],y:m[13]-.12,z:m[14],yaw:Math.atan2(m[8],m[10])};setupScreen();}
 let resetPressed=false,rayIndex=0;
 if(viewer&&session.visibilityState==='visible')for(const src of session.inputSources){
  if(!['left','right'].includes(src.handedness)||!src.gripSpace||!src.gamepad)continue;
  const hand=src.handedness,trigger=src.gamepad.buttons[0]?.value||0,grip=!!src.gamepad.buttons[1]?.pressed;
  const rayPose=src.targetRaySpace?frame.getPose(src.targetRaySpace,space):null;let hit=null;
  if(rayPose&&screenAnchor){
   const m=rayPose.transform.matrix,origin=[m[12],m[13],m[14]],direction=[-m[8],-m[9],-m[10]];hit=P.rayHit(origin,direction,screenAnchor);
   const ray=rays[rayIndex++];if(ray){const length=hit?hit.t:2.;ray.line=true;ray.hidden=false;gl.bindBuffer(gl.ARRAY_BUFFER,ray.buffer);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([...origin,0,0,...origin.map((v,i)=>v+length*direction[i]),1,1]),gl.DYNAMIC_DRAW);}
  }
  if(hit){cursors.push(hit);if(trigger>.6&&!lastTrigger[hand]){captured.add(hand);const action=P.buttonAt(hit.u,hit.v);if(action)sendAction(action);}}
  if(P.captureInput(captured.has(hand),hit,trigger,grip,trigger>.6&&!lastTrigger[hand]))captured.add(hand);else captured.delete(hand);
  const block=captured.has(hand);lastTrigger[hand]=trigger>.6;
  const p=frame.getPose(src.gripSpace,space);if(p&&!p.emulatedPosition)controllers[hand]={...poseOf(p),grip:!block&&grip,trigger:block?0:trigger,...(hardware()?{physicalGrip:grip,physicalTrigger:trigger,trigger_valid:!block,
   // Lift is hold-to-move on the backend: B/Y (buttons[5]) up, A/X (buttons[4]) down.
   face_buttons:{lower:!block&&!!src.gamepad.buttons[4]?.pressed,upper:!block&&!!src.gamepad.buttons[5]?.pressed}}:{})};
  if(!continuous()&&!block)resetPressed=resetPressed||!!src.gamepad.buttons[4]?.pressed;
 }
 if(resetPressed&&!lastResetButton)resetTask();lastResetButton=resetPressed;
 if(hardware()){
  lastPoseFrameAt=performance.now();rawHands={left:!!controllers.left,right:!!controllers.right};rawHeadValid=!!viewer&&!viewer.emulatedPosition;
  if(rawHands.left||rawHands.right)poseFrames++;
 }
 if(t-lastSent>16){send(controllers,viewer&&!viewer.emulatedPosition?poseOf(viewer):null);lastSent=t;}
 gl.bindFramebuffer(gl.FRAMEBUFFER,layer.framebuffer);if(xrMode==='passthrough')gl.clearColor(0,0,0,0);else gl.clearColor(.035,.06,.08,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 if(program){
  for(const feed of feeds)if(feed.ready){gl.bindTexture(gl.TEXTURE_2D,feed.texture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,feed.image);feed.ready=false;}
  if(t-panelLast>50){drawPanel();panelLast=t;}
  if(viewer)for(const view of viewer.views){const v=layer.getViewport(view);gl.viewport(v.x,v.y,v.width,v.height);draw(view);}
 }
}
function holdIfEnabled(){if(desktopConsole||observing)return;if(hardware()){hardwareCalibration.interrupt('操作暂停。');calibrationRequest=null;}if(telemetry.control?.enabled)sendAction(continuous()?'input_pause':'hold');}
function updateDirectEntry(){
 const button=$('#enter-three'),blocked=hardware()&&!(telemetry.cameras?.backend==='real'&&telemetry.cameras?.configured);
 const disabled=!!session||xrBusy||blocked;
 const label=hardware()?'直接进入真实三相机':'直接进入仿真三屏';
 if(button.disabled!==disabled)button.disabled=disabled;
 if(button.textContent!==label)button.textContent=label;
}
function updateView(){
 updateDirectEntry();
 const passthrough=viewMode.value==='passthrough';
 $('#camera-feeds').hidden=passthrough;
 viewMode.disabled=!!session||xrBusy;enter.disabled=xrBusy||(!session&&!xrSupport[viewMode.value]);
 enter.textContent=session?'退出头显':passthrough?'进入透视操作':(hardware()?'进入真实三相机':'进入仿真三屏');
 $('#view-help').textContent=passthrough
   ?xrSupport.passthrough?'透视操作：直接看真实环境，仅显示悬浮控制板。面向机械臂进入；调整位置请退出、换一个朝向再进入。'+(hardware()?'当前控制双臂真机，夹爪未使能。':'当前仍只控制仿真。')
   :'此浏览器未报告 WebXR 透视支持。可在 Quest 系统透视环境中打开浮动浏览器、缩小窗口操作按钮；连续手柄遥操作需要支持 immersive-ar 的浏览器。'
  :hardware()?'真实三相机：左腕、胸部、右腕；画面过期会隐藏，断流时后端保持。':'仿真三屏：沉浸显示左腕、胸前、右腕虚拟相机。';
 if(inputOnly){
  viewMode.value='passthrough';viewMode.hidden=true;$('#enter-three').hidden=true;
  $('#camera-feeds').hidden=true;
  enter.textContent=session?'停止手柄采集':'开始手柄采集（无悬浮面板）';
  $('#view-help').textContent=hardware()?'Quest 只采集手柄；电脑网页负责准备姿态、VR遥操作及校准。按住内侧握把键跟随，松开保持；有效追踪停止时后端保持。':continuous()?'连续跟随：双手松握静止自动校准一次，然后握把按住跟随、松开保持。A/B/X/Y 无动作，状态看电脑仿真角落。':'只采集两只手柄，不显示悬浮面板或相机视频。电脑看仿真窗口和控制台。摘下后若系统暂停，后端会保持。';
 }
 if(desktopConsole){
  viewMode.hidden=true;enter.hidden=true;$('#enter-three').hidden=true;
  $('#view-help').textContent=hardware()?'电脑真机控制台：在这里启动采集、选择准备姿态、点击VR遥操作并查看校准。Quest 专门采集手柄，两端不会抢占连接。':'电脑仿真控制台：不会占用头显输入连接。Quest 打开同地址加 ?input=1，点击开始手柄采集。仿真画面看 MuJoCo 窗口。';
 }
}
viewMode.onchange=updateView;
enter.onclick=async()=>{
 if(xrBusy)return;
 try{
  if(session){await session.end();return;}
  if(desktopConsole)throw Error('请在 Quest 的手柄采集页进入 XR');
  if(inputOnly&&!hardware()&&!['fixed','calibrated'].includes(telemetry.input?.reference_mode))throw Error('纯输入页需要固定或显式校准参考系的 WebXR 仿真后端');
  if(!navigator.xr?.requestSession)throw Error('WebXR不可用：请在Quest浏览器直接打开本页HTTPS地址，并允许VR权限');
  xrBusy=true;xrMode=viewMode.value;updateView();
  session=await navigator.xr.requestSession(xrMode==='passthrough'?'immersive-ar':'immersive-vr',{requiredFeatures:['local-floor']});
  session.addEventListener('end',()=>{holdIfEnabled();disposeScreens();session=null;xrMode=null;screenAnchor=null;captured.clear();updateView();});
  if(xrMode==='passthrough'&&!['alpha-blend','additive'].includes(session.environmentBlendMode))throw Error('运行时未提供透明背景。请使用 Quest 系统透视中的浮动浏览器。');
  sessionId=uuid();lastSent=0;panelLast=0;captured.clear();for(const hand of ['left','right'])lastTrigger[hand]=false;
  gl=$('#xr').getContext('webgl',{xrCompatible:true,alpha:true});if(!gl)throw Error('WebGL 不可用');
  await gl.makeXRCompatible();layer=new XRWebGLLayer(session,gl,{alpha:true});session.updateRenderState({baseLayer:layer});space=await session.requestReferenceSpace('local-floor');screenAnchor=null;
  space.addEventListener('reset',()=>{referenceEpoch++;holdIfEnabled();});
  session.addEventListener('visibilitychange',()=>{if(session.visibilityState!=='visible')holdIfEnabled();});
  session.requestAnimationFrame(onFrame);
 }catch(e){
  if(session)await session.end();
  $('#view-help').textContent=`无法进入头显：${e.message} 若仅需看真实环境和点按钮，请使用系统透视中的浮动浏览器。`;
 }finally{xrBusy=false;updateDirectEntry();viewMode.disabled=!!session;enter.disabled=!session&&!xrSupport[viewMode.value];enter.textContent=session?'退出头显':viewMode.value==='passthrough'?'进入透视操作':(hardware()?'进入真实三相机':'进入仿真三屏');if(inputOnly)enter.textContent=session?'停止手柄采集':'开始手柄采集（无悬浮面板）';}
};
$('#enter-three').onclick=()=>{
 if(xrBusy||session||hardware()&&!(telemetry.cameras?.backend==='real'&&telemetry.cameras?.configured))return;
 viewMode.value='simulation';updateView();
 // Call in the original click gesture; no async support probe before requestSession.
 return enter.onclick();
};
function expireImage(feed){
 if(feed.valid&&hardware()&&xrMode==='simulation')sendAction('hold');
 feed.valid=false;feed.ready=false;feed.validUntil=0;
 $('#preview-'+feed.name).src='data:image/svg+xml,'+encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"><rect width="640" height="480" fill="#101925"/><text x="50" y="240" fill="white" font-size="28">Camera unavailable / no live frame</text></svg>');
}
async function refreshImage(feed){
 if(inputOnly||desktopConsole||feed.fetching||viewMode.value==='passthrough')return;feed.fetching=true;let url=null;
 const requestedAt=performance.now();
 try{const response=await fetch(`/cameras/${feed.name}.jpg${pair?'?pair='+encodeURIComponent(pair):''}`, {cache:'no-store',signal:AbortSignal.timeout(2500)});if(!response.ok){expireImage(feed);return;}
  url=URL.createObjectURL(await response.blob());const next=new Image();next.src=url;await next.decode();
  const age=Number(response.headers?.get('X-Frame-Age-Ms')||0)+performance.now()-requestedAt;
  if(!Number.isFinite(age)||age>=500){expireImage(feed);return;}
  feed.image=next;feed.ready=true;feed.valid=true;feed.validUntil=performance.now()+500-age;$('#preview-'+feed.name).src=url;if(feed.url)URL.revokeObjectURL(feed.url);feed.url=url;url=null;
 }catch(e){expireImage(feed);}finally{if(url)URL.revokeObjectURL(url);feed.fetching=false;}
}
window.addEventListener('pagehide',()=>{pageLeaving=true;if(reconnectTimer!==null)clearTimeout(reconnectTimer);holdIfEnabled();ws?.close();});
window.addEventListener('pageshow',()=>{pageLeaving=false;connect();});
document.addEventListener('visibilitychange',()=>{if(document.hidden)holdIfEnabled();else connect();});
setInterval(()=>{transmit({action:'status',...(hardware()&&!desktopConsole&&!observing?{input_state:inputState()}:{})});renderStatus();},200);setInterval(()=>feeds.forEach(feed=>{if(feed.valid&&performance.now()>feed.validUntil)expireImage(feed);refreshImage(feed);}),33);feeds.forEach(refreshImage);renderStatus();connect();
(async()=>{
 try{
  const response=await fetch('/health',{cache:'no-store'});
  if(!response.ok)return;
  const health=await response.json();
  if(!['hardware','simulation'].includes(health.backend))return;
  connectionBackend=health.backend;
  if(health.pairing===false){pairingRequired=false;$('#pair-form').hidden=true;}
  $('#pair-form').hidden=fresh()||!needsPairing();
 }catch(e){/* A failed health check never implies that a password is needed. */}
})();
(async()=>{
 await Promise.allSettled(Object.entries({passthrough:'immersive-ar',simulation:'immersive-vr'}).map(async([key,mode])=>{xrSupport[key]=!!(await navigator.xr?.isSessionSupported(mode));}));
 updateView();
})();
