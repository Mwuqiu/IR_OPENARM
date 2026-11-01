const assert = require('node:assert/strict');
const P = require('../sim/vr_panel.js');
for (const yaw of [0, .7, -1.4, Math.PI]) {
  const anchor = {x: 2, y: 1.5, z: -.3, yaw};
  const c = Math.cos(yaw), s = Math.sin(yaw);
  for (let i = 0; i < 8; i++) {
    const r = P.rect(i), u = (r.x + r.w/2)/1600, v = (r.y + r.h/2)/620;
    const x = P.spec.x + (u-.5)*P.spec.width;
    const y = P.spec.y + (.5-v)*P.spec.height, z = P.spec.z;
    const ray = [c*x+s*z, y, -s*x+c*z];
    const hit = P.rayHit([anchor.x, anchor.y, anchor.z], ray, anchor);
    assert(hit);
    assert.equal(P.buttonAt(hit.u, hit.v), P.actions[i].id);
    assert.equal(P.rayHit([anchor.x, anchor.y, anchor.z], ray.map(v => -v), anchor), null);
  }
  assert.equal(P.rayHit([anchor.x, anchor.y, anchor.z], [0, 1, 0], anchor), null);
}
assert.equal(P.buttonAt(.005, .005), null);
console.log('32个按钮射线命中、反向/平行射线与面板空白区域检查通过');

for(const a of P.localActions)assert.equal(P.buttonAt((a.x+a.w/2)/1600,(a.y+a.h/2)/620),a.id);
// Hovering while teleoperating must not release the clutch; an actual UI
// click captures input until both controls release away from the panel.
assert.equal(P.captureInput(false,{u:.5,v:.5},0,true,false),false);
assert.equal(P.captureInput(false,{u:.5,v:.5},1,true,true),true);
assert.equal(P.captureInput(true,null,0,true,false),true);
assert.equal(P.captureInput(true,{u:.5,v:.5},0,false,false),true);
assert.equal(P.captureInput(true,null,0,false,false),false);
