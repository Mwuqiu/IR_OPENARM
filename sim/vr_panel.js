/* Geometry and action descriptions shared by the browser and pointer tests. */
(function(root){
'use strict';
const actions=[
 {id:'enable',title:'使能并保持',hint:'当前位置接管，不自动运动',icon:'01'},
 {id:'gravity',title:'重力补偿模式',hint:'取消位置刚度，保留补偿与阻尼',icon:'02'},
 {id:'ready',title:'进入准备姿态',hint:'平滑到达双臂 VR 起始姿态',icon:'03'},
 {id:'vr',title:'VR 遥操作',hint:'先校准位置，再按住内侧握把键跟随',icon:'04'},
 {id:'route',title:'执行示教路径',hint:'初始姿态→抓取姿态，需先手动到初始姿态',icon:'RT'},
 {id:'strong',title:'全力矩保持',hint:'分档加满刚度与力矩，原地不动；选其他模式退出',icon:'MAX'},
 {id:'record',title:'开始录制',hint:'重力补偿下录制拖动轨迹（含夹爪）',icon:'⏺'},
 {id:'record_stop',title:'停止录制',hint:'结束录制并保存到磁盘',icon:'⏹'},
 {id:'replay',title:'回放轨迹',hint:'全力矩 PD 复刻上次录制的轨迹',icon:'▶'},
 {id:'jog',title:'微调关节',hint:'输入关节增量，双臂平滑移动',icon:'↕',prompt:true},
 {id:'goto',title:'移到姿态',hint:'移到指定的绝对关节角度',icon:'⇥',prompt:true},
 {id:'zero',title:'回到零位',hint:'空场景专用，平滑回到模型零位',icon:'05'},
 {id:'hold',title:'保持当前位置',hint:'停止跟随或过渡，保留主动支撑',icon:'06'},
 {id:'disable',title:'双臂失能',hint:'输出清零，手臂将失去支撑',icon:'OFF'},
 {id:'reset_task',title:'重置方块',hint:'恢复物体，不改变机械臂姿态',icon:'TASK'}
];
const modes={hold:'位置保持',gravity:'重力补偿',vr:'VR 遥操作',moving_ready:'前往准备姿态',moving_zero:'平滑回零',moving_route:'示教路径中',strong:'全力矩保持',disabled:'已失能'};
const spec={width:1.6,height:.62,x:0,y:-.30,z:-1.35};
// Pointing alone must not release the clutch. Capture an actual UI click,
// then require releasing both controls away from the panel before rearming.
function captureInput(wasCaptured,hit,trigger,grip,pressed){
 let captured=wasCaptured;
 if(hit&&trigger>.6&&pressed)captured=true;
 if(!grip&&trigger<.1&&!hit)captured=false;
 return captured;
}
function rayHit(origin,direction,anchor){
 const c=Math.cos(anchor.yaw),s=Math.sin(anchor.yaw),dx=origin[0]-anchor.x,dz=origin[2]-anchor.z;
 const o=[c*dx-s*dz,origin[1]-anchor.y,s*dx+c*dz];
 const d=[c*direction[0]-s*direction[2],direction[1],s*direction[0]+c*direction[2]];
 if(Math.abs(d[2])<1e-6)return null;
 const t=(spec.z-o[2])/d[2];if(t<=0)return null;
 const u=(o[0]+t*d[0]-spec.x)/spec.width+.5,v=.5-(o[1]+t*d[1]-spec.y)/spec.height;
 return u>=0&&u<=1&&v>=0&&v<=1?{u,v,t}:null;
}
function rect(index){return {x:24+(index%4)*394,y:152+Math.floor(index/4)*178,w:370,h:156};}
const localActions=[{id:'reconnect',title:'重新连接',x:990,y:20,w:260,h:65},{id:'exit_xr',title:'退出沉浸式',x:1280,y:20,w:290,h:65}];
function buttonAt(u,v){const x=u*1600,y=v*620;for(const a of localActions){if(x>=a.x&&x<=a.x+a.w&&y>=a.y&&y<=a.y+a.h)return a.id;}for(let i=0;i<actions.length;i++){const r=rect(i);if(x>=r.x&&x<=r.x+r.w&&y>=r.y&&y<=r.y+r.h)return actions[i].id;}return null;}
// Hardware page calibration. The server still captures the current TCP on each
// clutch press; the sampled world origin and head direction stay fixed here.
class HardwareCalibration{
 constructor(){this.reset();}
 reset(message='点击「VR遥操作」开始位置校准。'){
  this.stage='idle';this.message=message;this.samples=[];this.reference=null;this.lastTime=null;this.progress=0;
 }
 begin(){this.reset();this.stage='waiting';this.message='等待遥操作确认；随后面向机器人，双手放在身前。';}
 interrupt(message){this.reset(message+' 请重新点击「VR遥操作」校准。');this.stage='interrupted';}
 update(controllers,head,now){
  if(!['sampling','ready'].includes(this.stage))return;
  const poses=[head,controllers.left,controllers.right];
  const valid=poses.every(p=>p&&p.position?.length===3&&p.quaternion?.length===4&&[...p.position,...p.quaternion].every(Number.isFinite)&&Math.abs(Math.hypot(...p.quaternion)-1)<.02);
  const gap=this.lastTime!==null&&(now-this.lastTime>250||now<=this.lastTime);
  this.lastTime=now;
  if(this.stage==='ready'){
   if(!valid||gap)this.interrupt('手柄/头显追踪中断，已停止跟随。');
   return;
  }
  const idle=valid&&['left','right'].every(s=>!(controllers[s].physicalGrip??controllers[s].grip)&&(controllers[s].physicalTrigger??controllers[s].trigger??0)<.1);
  if(!idle||gap){this.samples=[];this.progress=0;this.message=!valid?'校准中：等待头显和左右手柄有效追踪。':'校准中：不要按内侧握把键或扳机，双手放在身前静止约1秒。';return;}
  const [x,y,z,w]=head.quaternion;
  if(Math.hypot(-2*(x*z+w*y),-(1-2*(x*x+y*y)))<.2){this.samples=[];this.progress=0;this.message='校准中：请抬头面向机器人。';return;}
  const first=this.samples[0];
  const stable=!first||poses.every((p,i)=>Math.hypot(...p.position.map((v,j)=>v-first.poses[i].position[j]))<.02&&Math.abs(p.quaternion.reduce((s,v,j)=>s+v*first.poses[i].quaternion[j],0))>Math.cos(3*Math.PI/180));
  if(!stable){this.samples=[];this.progress=0;}
  this.samples.push({time:now,poses:poses.map(p=>({position:[...p.position],quaternion:[...p.quaternion]}))});
  this.progress=Math.min(1,(now-this.samples[0].time)/1000);
  this.message=`位置校准中 ${Math.round(this.progress*100)}%：面向机器人，双手静止，内侧握把键和扳机不要按。`;
  if(this.progress<1||this.samples.length<20)return;
  const mean=i=>[0,1,2].map(j=>this.samples.reduce((s,v)=>s+v.poses[i].position[j],0)/this.samples.length);
  const q0=this.samples[0].poses[0].quaternion;
  const q=[0,1,2,3].map(j=>this.samples.reduce((s,v)=>{const q=v.poses[0].quaternion;return s+q[j]*(q.reduce((a,b,k)=>a+b*q0[k],0)<0?-1:1);},0));
  const length=Math.hypot(...q);
  this.reference={origin:mean(1).map((v,j)=>(v+mean(2)[j])/2),head:{position:mean(0),quaternion:q.map(v=>v/length)}};
  this.samples=[];this.stage='ready';
  this.message='校准成功：按住左/右手柄内侧握把键，对应臂跟随；松开即保持。';
 }
 packet(controllers){
  const mapped={};
  for(const side of ['left','right'])if(controllers[side]){
   const {physicalGrip,physicalTrigger,...p}=controllers[side];
   mapped[side]={...p,grip:this.stage==='ready'&&p.grip===true,trigger:this.stage==='ready'?p.trigger:0,trigger_valid:this.stage==='ready'&&p.trigger_valid!==false};
   if(this.reference)mapped[side].position=p.position.map((v,i)=>v-this.reference.origin[i]);
  }
  return {controllers:mapped,head:this.reference?{...this.reference.head,position:this.reference.head.position.map((v,i)=>v-this.reference.origin[i])}:null};
 }
}
const api={HardwareCalibration,captureInput,localActions,actions,modes,spec,rayHit,rect,buttonAt};root.OpenArmPanel=api;if(typeof module!=='undefined')module.exports=api;
})(globalThis);
