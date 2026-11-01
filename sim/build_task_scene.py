"""Add the repeatable cube-in-basket task to the approved dual-arm model."""
from pathlib import Path
import xml.etree.ElementTree as E


def add_task_scene(model_path):
    p = Path(model_path)
    r=E.parse(p).getroot()
    # Idempotent task additions; keep the approved complete robot and local mesh references.
    w=r.find('worldbody')
    for b in list(w):
     if b.get('name','').startswith('task_'):w.remove(b)
    for site in list(w.findall('site')):
     if site.get('name','').startswith('task_'):w.remove(site)
    def geom(parent,name,kind,size,pos,rgba,**kw):
     return E.SubElement(parent,'geom',dict(name=name,type=kind,size=size,pos=pos,rgba=rgba,contype='1',conaffinity='3',friction='1.2 0.01 0.001',solref='0.008 1',**kw))
    table=E.SubElement(w,'body',name='task_table')
    geom(table,'task_table_top','box','.29 .48 .025','.40 .03 .295','.36 .25 .17 1')
    for x in (.16,.64):
     for y in (-.38,.44):geom(table,f'task_leg_{x}_{y}','box','.022 .022 .135',f'{x} {y} .135','.18 .21 .25 1')
    basket=E.SubElement(w,'body',name='task_basket',pos='.40 .08 .32')
    geom(basket,'task_basket_bottom','box','.085 .085 .008','0 0 .008','.10 .54 .64 1')
    for axis in ('x','y'):
     for sign in (-1,1):
      size='.007 .092 .045' if axis=='x' else '.078 .007 .045'
      pos=f'{sign*.085} 0 .061' if axis=='x' else f'0 {sign*.085} .061'
      geom(basket,f'task_basket_{axis}_{sign}','box',size,pos,'.12 .65 .74 .85')
    cube=E.SubElement(w,'body',name='task_cube',pos='.35 .32 .345')
    E.SubElement(cube,'freejoint',name='task_cube_free')
    geom(cube,'task_cube_geom','box','.022 .022 .022','0 0 0','.98 .43 .10 1',mass='.06',condim='4')
    E.SubElement(cube,'site',name='task_cube_mark',pos='0 0 .0225',size='.008',rgba='1 .85 .4 1')
    for side in ('left','right'):
     for i in (1,2):
      finger=r.find(f".//body[@name='openarm_{side}_ee_link{i}']")
      for old in list(finger.findall('geom')):
       if old.get('name','').endswith('_pad'):finger.remove(old)
      # Soft box pads near the fingertips. Contacts only with task objects.
      sign=(-1 if i==1 else 1)*(1 if side=='left' else -1)
      E.SubElement(finger,'geom',name=f'task_{side}_finger{i}_pad',type='box',size='.018 .007 .022',pos=f'0 {sign*.002} -.078',rgba='.15 .21 .24 1',contype='2',conaffinity='1',friction='1.5 .02 .002',solref='.008 1',mass='0')
     ee=r.find(f".//body[@name='openarm_{side}_ee_base_link']")
     site=ee.find("site[@name='task_"+side+"_grasp']")
     if site is None:E.SubElement(ee,'site',name=f'task_{side}_grasp',pos='-.00143 0 -.146',size='.005',rgba='.2 1 .5 .8')
    eq=r.find('equality')
    for old in list(eq):
     if old.get('name','').startswith('task_'):eq.remove(old)
    for side in ('left','right'):
     E.SubElement(eq,'weld',name=f'task_{side}_grasp_weld',body1=f'openarm_{side}_ee_base_link',body2='task_cube',active='false',solref='.02 1',solimp='.9 .95 .001')
    E.indent(r,space='  ');E.ElementTree(r).write(p,encoding='unicode')
    from cameras import add_cameras
    add_cameras(p)
    from build_teleop_scene import build_teleop_scene
    build_teleop_scene(p, p.with_name('openarm_v2_teleop.xml'))


if __name__ == '__main__':
    add_task_scene(Path(__file__).with_name('openarm_v2_dual.xml'))
