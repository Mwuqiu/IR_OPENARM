const assert=require('node:assert/strict');
const {HardwareCalibration}=require('../sim/vr_panel.js');
const pose=(x=0,y=1,z=-.4)=>({position:[x,y,z],quaternion:[0,0,0,1]});
const hands=()=>({left:{...pose(-.2),grip:false,trigger:0},right:{...pose(.2),grip:false,trigger:0}});
function sample(c,start=0){for(let t=start;t<=start+1000;t+=20)c.update(hands(),pose(0,1.6,0),t);}
function begin(){const c=new HardwareCalibration();c.begin();c.stage='sampling';return c;}
{
 const c=new HardwareCalibration();
 assert.equal(c.packet({...hands(),left:{...pose(),grip:true}}).controllers.left.grip,false);
 assert.equal(c.packet(hands()).controllers.left.trigger_valid,false,'calibration blocks independent gripper input');
 c.begin();sample(c);assert.equal(c.stage,'waiting','server acknowledgement is required');
 c.stage='sampling';
 const held=hands();held.left.physicalGrip=true;held.left.grip=false;
 for(let t=0;t<1500;t+=20)c.update(held,pose(),t);
 assert.equal(c.stage,'sampling','UI capture cannot hide an actual held grip');
 const trigger=hands();trigger.right.physicalTrigger=.5;
 for(let t=1500;t<3000;t+=20)c.update(trigger,pose(),t);
 assert.equal(c.progress,0);
 sample(c,3000);assert.equal(c.stage,'ready');
}
{
 const c=begin();sample(c);
 assert.equal(c.stage,'ready');assert.match(c.message,/校准成功/);
 const a=hands();a.left.grip=true;
 const first=c.packet(a),moved=hands();moved.left.grip=true;moved.left.position[0]+=.1;
 moved.right.grip=true;moved.right.position[1]+=.04;
 // Rotating the head after calibration cannot rotate the arm mapping.
 c.update(moved,{position:[.1,1.6,0],quaternion:[0,Math.sin(.6),0,Math.cos(.6)]},1020);
 const second=c.packet(moved);
 assert(Math.abs(second.controllers.left.position[0]-first.controllers.left.position[0]-.1)<1e-10);
 assert.deepEqual(second.head,first.head);
 assert(Math.abs(first.controllers.left.position[2])<1e-10,'sampled origin is used');
 a.right.grip=false;
 assert.equal(c.packet(a).controllers.left.grip,true);
 assert.equal(c.packet(a).controllers.right.grip,false,'per-arm clutch remains independent');
 c.update({left:a.left},pose(),1040);
 assert.equal(c.stage,'interrupted');assert.equal(c.packet(a).controllers.left.grip,false);
 c.update(a,pose(),1060);assert.equal(c.stage,'interrupted','recovery must not auto-arm');
}
{
 const c=begin();
 for(let t=0;t<=1600;t+=20){const p=hands();p.left.position[0]+=.0001*t;c.update(p,pose(),t);}
 assert.equal(c.stage,'sampling','slow drift must restart the stable window');
 sample(c,1620);assert.equal(c.stage,'ready');
 c.update(hands(),pose(),3000);assert.equal(c.stage,'interrupted','stalled XR frames invalidate reference');
}
{
 const c=begin();for(let t=0;t<=700;t+=20)c.update(hands(),pose(),t);
 c.update({},pose(),720);assert.equal(c.progress,0);
 for(let t=740;t<=1500;t+=20)c.update(hands(),pose(),t);
 assert.equal(c.stage,'sampling','missing poses cannot count toward stable duration');
 const tilted={position:[0,1,0],quaternion:[Math.sin(Math.PI/4),0,0,Math.cos(Math.PI/4)]};
 c.update(hands(),tilted,1520);assert.equal(c.progress,0);
 assert.match(c.message,/抬头/);
}
console.log('Hardware calibration stability, physical controls, reference use, independent clutches and loss lockout passed');
