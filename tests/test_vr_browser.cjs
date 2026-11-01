const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const P=require('../sim/vr_panel.js');
function make(hash='#pair=test-pair',search=''){
 const elements=new Map();
 function element(key){if(!elements.has(key))elements.set(key,{value:key==='#view-mode'?'passthrough':'',textContent:'',hidden:false,disabled:false,classList:{toggle(){}},append(){},querySelector(s){return element(key+' '+s);}});return elements.get(key);}
 const sockets=[],timers=[],events={};let id=0;
 class WS{static OPEN=1;static CONNECTING=0;constructor(url){this.url=url;this.readyState=1;this.bufferedAmount=0;this.sent=[];sockets.push(this);}send(v){this.sent.push(JSON.parse(v));}close(){this.readyState=3;this.onclose?.({code:1000});}}
 const context={OpenArmPanel:P,document:{querySelector:element,createElement:()=>element('button'+id++),addEventListener(){}},window:{addEventListener(n,f){events[n]=f;}},WebSocket:WS,Image:class{},localStorage:{getItem(){return null;},setItem(k,v){this[k]=v;}},crypto:{randomUUID:()=>`id-${++id}`},performance:{now:()=>100},URLSearchParams,location:{host:'127.0.0.1:8451',hash},navigator:{},setInterval(){},setTimeout(f,ms){timers.push({f,ms});return timers.length;},clearTimeout(){},fetch:()=>Promise.resolve({ok:false}),AbortSignal:{timeout(){}},console};
 context.location.search=search;
 vm.createContext(context);vm.runInContext(fs.readFileSync('sim/vr.js','utf8'),context);
 const socket=sockets[0];socket.onopen();return {context,element,socket,sockets,timers,events};
}
{
 const {context,element,socket}=make();
 assert.equal(socket.url,'wss://127.0.0.1:8451/ws?pair=test-pair');
 const c={backend:'hardware',enabled:false,disabled_confirmed:false,local_authorized:true,mode:'disabled',allowed_actions:['disable','status'],fault:'lost feedback'};
 socket.onmessage({data:JSON.stringify({control:c,scene:'real-teleop',left:{joint_deg:[1,2,3,4,5,6,7]}})});
 assert.match(element('#backend-label').textContent,/真机/);
 assert.equal(element('#enabled-label').textContent,'失能未确认');
 assert.match(element('#status').textContent,/故障已锁定/);
 assert.equal(element('#view-mode option[value="simulation"]').disabled,true);
 assert.match(element('#joints-left').textContent,/J1 1°/);
 vm.runInContext("sendAction('disable')",context);
 assert.equal(socket.sent.at(-1).action,'disable');
 assert.equal(socket.sent.at(-1).session.startsWith('id-'),true);
}
{
 const {element,socket}=make();
 socket.onmessage({data:JSON.stringify({control:{backend:'simulation',enabled:true,mode:'vr',allowed_actions:['hold','disable']}})});
 assert.match(element('#backend-label').textContent,/仅仿真/);
 assert.equal(element('#view-mode option[value="simulation"]').disabled,false);
}
{
 const {context,socket,sockets,timers,events}=make();
 socket.onmessage({data:JSON.stringify({control:{backend:'hardware',enabled:true,mode:'vr',local_authorized:true,allowed_actions:['hold','disable','vr']}})});
 vm.runInContext("sendAction('vr')",context);
 const oldSession=socket.sent.at(-1).session;
 socket.close();assert.equal(timers.length,1);assert.equal(timers[0].ms,800);
 timers[0].f();assert.equal(sockets.length,2);
 const next=sockets[1];next.onopen();
 assert.equal(next.sent.length,1);assert.equal(next.sent[0].action,'status');
 vm.runInContext("sendAction('vr')",context);assert.equal(next.sent.length,1);
 assert.notEqual(next.sent[0].session,oldSession);
 assert.match(next.url,/pair=test-pair/);
 // A late callback from the old socket cannot clobber the new connection.
 socket.onclose({code:1006});assert.equal(timers.length,1);
 events.pagehide();assert.equal(timers.length,1);
}
{
 const {context,element,socket,sockets}=make('');
 assert.equal(socket.url,'wss://127.0.0.1:8451/ws');
 socket.onerror();assert.equal(element('#pair-form').hidden,false);
 assert.match(element('#status').textContent,/6 位配对码/);
 element('#pair-code').value='123456';
 context.fetch=async()=>({ok:true});
 (async()=>{
  await element('#pair-form').onsubmit({preventDefault(){}});
  assert.equal(sockets.at(-1).url,'wss://127.0.0.1:8451/ws?pair=123456');
  assert.equal(context.localStorage['openarm-pair'],'123456');
 })().catch(e=>{console.error(e);process.exitCode=1;});
}
{
 const {context,socket,sockets}=make();socket.close();
 vm.runInContext('session={end:()=>{globalThis.didExit=true;return Promise.resolve();}};sendAction("exit_xr")',context);
 assert.equal(context.didExit,true);
 vm.runInContext('sendAction("reconnect")',context);assert.equal(sockets.length,2);
 assert(P.actions.some(a=>a.id==='vr'));
}
console.log('Browser hardware/simulation labels, actual angles, unconfirmed disable, fault gating and pairing checks passed');
{
 const {element,socket}=make();
 socket.onmessage({data:JSON.stringify({control:{backend:'hardware',enabled:true,gripper_enabled:true,mode:'vr',allowed_actions:['hold','disable']}})});
 assert.match(element('#backend-note').textContent,/双夹爪已使能/);
 assert.doesNotMatch(element('#backend-note').textContent,/夹爪保持失能/);
}
// Physical video is selectable only with explicit real camera configuration.
{
 const {context,element,socket}=make();
 socket.onmessage({data:JSON.stringify({control:{backend:'hardware',enabled:true,mode:'vr',allowed_actions:['hold','disable']},cameras:{backend:'real',configured:true,ready:true}})});
 assert.equal(element('#view-mode option[value="simulation"]').disabled,false);
 assert.match(element('#view-mode option[value="simulation"]').textContent,/真实三相机/);
 vm.runInContext("xrMode='simulation';feeds[0].valid=true;feeds[0].ready=true;feeds[0].validUntil=600;expireImage(feeds[0]);",context);
 assert.equal(socket.sent.at(-1).action,'hold');
 assert.equal(vm.runInContext('feeds[0].valid',context),false);
 assert.equal(vm.runInContext('feeds[0].ready',context),false);
 assert.match(element('#preview-left_wrist').src,/Camera%20unavailable/);
}
(async()=>{
 const {context,element,socket}=make();
 await new Promise(resolve=>setImmediate(resolve)); // let initial no-frame fetches settle
 element('#view-mode').value='simulation';
 let request='';
 context.fetch=async url=>{request=url;return {ok:false};};
 vm.runInContext('feeds[1].valid=true',context);
 await vm.runInContext('refreshImage(feeds[1])',context);
 assert.equal(request,'/cameras/chest.jpg?pair=test-pair');
 assert.equal(vm.runInContext('feeds[1].valid',context),false);
 context.URL={createObjectURL:()=> 'blob:test',revokeObjectURL(){}};
 context.Image=class {decode(){return Promise.resolve();}};
 context.fetch=async()=>({ok:true,blob:async()=>({}),headers:{get:()=> '550'}});
 await vm.runInContext('refreshImage(feeds[1])',context);
 assert.equal(vm.runInContext('feeds[1].valid',context),false);
 context.fetch=async()=>({ok:true,blob:async()=>({}),headers:{get:()=> '10'}});
 await vm.runInContext('refreshImage(feeds[1])',context);
 assert.equal(vm.runInContext('feeds[1].valid',context),true);
 assert.equal(vm.runInContext('feeds[1].validUntil',context),590);
 console.log('Real camera mode, pairing URL, unavailable/expired frame clearing and hold checks passed');
})().catch(e=>{console.error(e);process.exitCode=1;});
{
 const {context,element,socket}=make();
 const frame={control:{backend:'simulation',enabled:false,mode:'disabled',allowed_actions:['enable']}};
 socket.onmessage({data:JSON.stringify(frame)});
 const option=element('#view-mode option[value="simulation"]');
 let value=option.textContent,writes=0;
 Object.defineProperty(option,'textContent',{get(){return value;},set(v){writes++;value=v;}});
 for(let n=0;n<30;n++)socket.onmessage({data:JSON.stringify(frame)});
 assert.equal(writes,0,'steady telemetry must not rebuild the open selection menu');
 assert.equal(element('#enter-three').disabled,false);
}
(async()=>{
 const {context,element,socket}=make();
 await new Promise(resolve=>setImmediate(resolve));
 socket.onmessage({data:JSON.stringify({control:{backend:'simulation',enabled:false,mode:'disabled',allowed_actions:['enable']}})});
 let requested=null;
 context.navigator.xr={requestSession(mode){requested=mode;return Promise.reject(new Error('TEST_PERMISSION_DENIED'));}};
 await element('#enter-three').onclick();
 assert.equal(requested,'immersive-vr');
 assert.equal(element('#view-mode').value,'simulation');
 assert.match(element('#view-help').textContent,/TEST_PERMISSION_DENIED/);
 assert.equal(element('#enter-three').disabled,false);
 socket.onmessage({data:JSON.stringify({control:{backend:'hardware',enabled:false,mode:'disabled',allowed_actions:[]}})});
 requested=null;await element('#enter-three').onclick();assert.equal(requested,null);
 console.log('Quest menu stability, direct immersive-vr entry, error feedback and hardware camera gating passed');
})().catch(e=>{console.error(e);process.exitCode=1;});
{
 const {context,socket}=make('', '?console=1');
 assert.equal(socket.url,'wss://127.0.0.1:8451/console');
 socket.onmessage({data:JSON.stringify({control:{backend:'simulation',mode:'vr',enabled:true,allowed_actions:['vr','hold','enable']}})});
 const count=socket.sent.length;
 vm.runInContext('send({left:{grip:true}})',context);
 assert.equal(socket.sent.length,count,'console must never send controller frames');
 vm.runInContext("sendAction('enable')",context);
 assert.equal(socket.sent.length,count,'console rejects unsupported action');
 vm.runInContext("sendAction('hold')",context);
 assert.equal(socket.sent.at(-1).action,'hold');
}
{
 const {context,element}=make('', '?input=1');
 vm.runInContext('updateView()',context);
 assert.equal(element('#enter-three').hidden,true);
 assert.equal(element('#view-mode').hidden,true);
 context.fetch=()=>{throw Error('input-only mode must not request video');};
 vm.runInContext('feeds.forEach(refreshImage)',context);
 console.log('Input-only no-video UI and separate simulation console checks passed');
}
for(const search of ['?input=1','?console=1','']){
 const {context,element,socket}=make('',search);
 socket.onmessage({data:JSON.stringify({control:{backend:'simulation',mode:'hold',enabled:true,allowed_actions:['hold']}})});
 socket.onerror();
 assert.equal(element('#pair-form').hidden,true);
 assert.doesNotMatch(element('#status').textContent,/6 位|请输入.*配对/);
 socket.close();
 assert.equal(element('#pair-form').hidden,true);
 assert.match(element('#status').textContent,/无需密码/);
}
console.log('Simulation connection failures never request hardware pairing codes');
// Desktop starts input before VR and mirrors Quest calibration without owning poses.
{
 const {context,element,socket,events}=make('#pair=test-pair','?console=1');
 const evaluate=code=>vm.runInContext(code,context);
 const control={backend:'hardware',enabled:true,mode:'hold',allowed_actions:['vr','hold','disable','ready']};
 const webxr={remote_start_supported:true,connected:false,xr_active:false};
 const update=()=>socket.onmessage({data:JSON.stringify({control,webxr})});update();
 evaluate("sendAction('vr')");const id=socket.sent.at(-1).request_id;
 assert.equal(socket.sent.at(-1).action,'start_input');
 assert.equal(socket.sent.filter(p=>p.action==='vr').length,0);
 webxr.start_result={id,ok:true};update();
 assert.equal(socket.sent.at(-1).action,'vr');
 control.mode='vr';control.last_action={id:socket.sent.at(-1).request_id,ok:true};
 Object.assign(webxr,{connected:true,xr_active:true,visibility:'visible',pose_frames:40,last_frame_age_ms:5,hands:{left:true,right:true},calibration:{stage:'ready',message:'校准成功',progress:1}});update();
 assert.match(element('#hardware-calibration-status').textContent,/校准成功/);
 assert.match(element('#input-diagnostics').textContent,/左 有效.*右 有效/);
 const count=socket.sent.length;evaluate('send({left:{grip:true}})');events.pagehide();
 assert.equal(socket.sent.length,count,'closing desktop or calling send cannot inject input or stop Quest');
}
// A desktop VR action starts calibration on the Quest source, not on the PC.
{
 const {context,socket,element}=make('#pair=test-pair','?input=1');
 const evaluate=code=>vm.runInContext(code,context);
 const control={backend:'hardware',enabled:true,mode:'hold',allowed_actions:['vr','hold','disable']};
 socket.onmessage({data:JSON.stringify({control})});
 control.mode='vr';control.last_action={id:'remote-vr',action:'vr',ok:true};
 socket.onmessage({data:JSON.stringify({control})});
 assert.equal(evaluate('hardwareCalibration.stage'),'sampling');
 assert.match(element('#hardware-calibration-status').textContent,/未启动 XR/);
 assert.equal(evaluate('lastVrAction'),'remote-vr');
}
// Hardware VR must acknowledge, calibrate, then allow independent grip input.
{
 const {context,element,socket}=make();
 let now=100;context.performance.now=()=>now;
 const control={backend:'hardware',mode:'hold',enabled:true,local_authorized:true,allowed_actions:['vr','hold','disable']};
 const update=()=>socket.onmessage({data:JSON.stringify({control})});update();
 const evaluate=code=>vm.runInContext(code,context);
 evaluate(`globalThis.neutralHead={position:[0,1.6,0],quaternion:[0,0,0,1]};
 globalThis.neutralHands={left:{position:[-.2,1,-.4],quaternion:[0,0,0,1],grip:false,trigger:0},right:{position:[.2,1,-.4],quaternion:[0,0,0,1],grip:false,trigger:0}};
 sendAction('vr');`);
 const request=socket.sent.at(-1);
 assert.equal(evaluate('hardwareCalibration.stage'),'waiting');
 evaluate('neutralHands.left.grip=true;send(neutralHands,neutralHead)');
 assert.equal(socket.sent.at(-1).controllers.left.grip,false);
 control.mode='vr';control.last_action={id:request.request_id,ok:true};update();
 assert.equal(evaluate('hardwareCalibration.stage'),'sampling');
 assert.equal(element('#hardware-calibration').hidden,false);
 evaluate('neutralHands.left.grip=false;captured.add("right")');
 for(now=120;now<=1120;now+=20)evaluate('send(neutralHands,neutralHead)');
 update();assert.equal(evaluate('hardwareCalibration.stage'),'ready');
 assert.match(element('#status').textContent,/校准成功/);
 assert.equal(evaluate('captured.size'),0,'calibration clears the earlier panel click capture');
 evaluate('neutralHands.left.grip=true;send(neutralHands,neutralHead)');
 assert.equal(socket.sent.at(-1).controllers.left.grip,true);
 assert.equal(socket.sent.at(-1).controllers.right.grip,false);
 assert.equal(socket.sent.at(-1).head.quaternion[3],1);
 assert(Math.abs(socket.sent.at(-1).controllers.left.position[2])<1e-9);
 now+=20;evaluate('neutralHands.left.grip=false;neutralHands.right.grip=true;send(neutralHands,neutralHead)');
 assert.equal(socket.sent.at(-1).controllers.left.grip,false);
 assert.equal(socket.sent.at(-1).controllers.right.grip,true);
 now+=20;evaluate('send({},null)');
 assert(socket.sent.some(p=>p.action==='hold'));
 assert.equal(evaluate('hardwareCalibration.stage'),'interrupted');
 now+=20;evaluate('send(neutralHands,neutralHead)');
 assert.equal(socket.sent.at(-1).controllers.right.grip,false);
 // Watchdog works even when XR stops producing frames entirely.
 control.mode='hold';control.last_action={id:socket.sent.findLast(p=>p.action==='hold').request_id,ok:true};update();evaluate("sendAction('vr')");
 control.mode='vr';control.last_action={id:socket.sent.at(-1).request_id,ok:true};update();
 evaluate('neutralHands.right.grip=false');
 const start=now;for(;now<=start+1000;now+=20)evaluate('send(neutralHands,neutralHead)');
 assert.equal(evaluate('hardwareCalibration.stage'),'ready');
 now+=300;update();assert.equal(evaluate('hardwareCalibration.stage'),'interrupted');
 console.log('Hardware VR acknowledgement, live UI, grip gating, panel release and no-frame watchdog passed');
}
// Preview controls never arm from a button already held on entry/recovery.
{
 const {context,element,socket}=make('', '?input=1');
 socket.onmessage({data:JSON.stringify({control:{backend:'simulation',mode:'preview',enabled:true,allowed_actions:['hold','preview_execute','calibrate_neutral','calibrate_finish','preview_mode']},input:{interaction_mode:'preview_execute',calibration:{aligned:true,stage:'aligned'}},preview:{validation:{accepted:true}}})});
 const evaluate=code=>vm.runInContext(code,context);
 assert.equal(element('#preview-controls').hidden,false);
 assert.equal(evaluate("previewButtonAction('right',[{},{},{},{},{pressed:true},{pressed:false}],true)"),null);
 assert.equal(evaluate("previewButtonAction('right',[{},{},{},{},{pressed:false},{pressed:false}],true)"),null);
 assert.equal(evaluate("previewButtonAction('right',[{},{},{},{},{pressed:true},{pressed:false}],true)"),'preview_execute');
 assert.equal(evaluate("previewButtonAction('right',[{},{},{},{},{pressed:true},{pressed:false}],true)"),null);
 evaluate("previewButtonAction('right',[],false)");
 assert.equal(evaluate("previewButtonAction('right',[{},{},{},{},{pressed:true}],true)"),null);
 evaluate(`
 delete previewButtons.left;delete previewButtons.right;
 globalThis.testButtons=[{value:0},{pressed:false},{},{},{pressed:false},{pressed:false}];
 globalThis.testPose={transform:{position:{x:.2,y:1.2,z:-.4},orientation:{x:0,y:0,z:0,w:1}}};
 session={requestAnimationFrame(){},visibilityState:'visible',inputSources:[{handedness:'right',gripSpace:{},gamepad:{buttons:testButtons}}]};
 gl={bindFramebuffer(){},clearColor(){},clear(){}};layer={framebuffer:{}};
 globalThis.testFrame={getViewerPose(){return testPose;},getPose(){return testPose;}};
 onFrame(100,testFrame);testButtons[4].pressed=true;onFrame(120,testFrame);
 `);
 assert.equal(socket.sent.at(-1).action,'preview_execute');
 assert(socket.sent.at(-2).controllers,'current pose must precede A action');
 const count=socket.sent.filter(p=>p.action==='preview_execute').length;
 evaluate('onFrame(140,testFrame)');
 assert.equal(socket.sent.filter(p=>p.action==='preview_execute').length,count);
 evaluate('testButtons[5].pressed=true;onFrame(160,testFrame)');
 assert.equal(socket.sent.at(-1).action,'hold','B works while an execute acknowledgement is pending');
 socket.onmessage({data:JSON.stringify({control:{backend:'hardware',mode:'hold',allowed_actions:['hold']},input:{interaction_mode:'preview_execute'}})});
 assert.equal(element('#preview-controls').hidden,true);
 assert.equal(evaluate("previewButtonAction('right',[{},{},{},{},{pressed:true}],true)"),null);
 console.log('Preview A/B edge handling, held-entry lockout, pose-before-execute and hardware separation passed');
}
// Continuous mode never dispatches A/B/X/Y, including after startup calibration.
{
 const {context,element,socket}=make('', '?input=1');
 socket.onmessage({data:JSON.stringify({control:{backend:'simulation',mode:'vr',enabled:true,allowed_actions:['vr','hold','input_pause']},input:{interaction_mode:'continuous',source:'webxr',calibration:{aligned:true,stage:'aligned'}},continuous:{arms:{}}})});
 assert.equal(element('#heading-calibration').hidden,true);
 assert.equal(element('#preview-controls').hidden,true);
 assert.match(element('#operation-help').textContent,/A\/B\/X\/Y 无动作/);
 vm.runInContext(`
 globalThis.testButtons=[{value:0},{pressed:false},{},{},{pressed:false},{pressed:false}];
 globalThis.testPose={transform:{position:{x:.2,y:1.2,z:-.4},orientation:{x:0,y:0,z:0,w:1}}};
 session={requestAnimationFrame(){},visibilityState:'visible',inputSources:['left','right'].map(handedness=>({handedness,gripSpace:{},gamepad:{buttons:testButtons}}))};
 gl={bindFramebuffer(){},clearColor(){},clear(){}};layer={framebuffer:{}};
 globalThis.testFrame={getViewerPose(){return testPose;},getPose(){return testPose;}};
 onFrame(100,testFrame);testButtons[4].pressed=true;testButtons[5].pressed=true;onFrame(120,testFrame);
 `,context);
 assert.equal(socket.sent.filter(p=>p.action&&p.action!=='status').length,0);
 vm.runInContext('holdIfEnabled()',context);
 assert.equal(socket.sent.at(-1).action,'input_pause');
 console.log('Continuous A/B/X/Y disabled and XR interruption uses grip-release rearm');
}
