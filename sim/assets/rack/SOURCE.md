# Actual competition rack mesh

`hengjia_actual.stl` is a FreeCAD tessellation of the supplied CAD model:

- Source: `/Users/wuqiu/Downloads/赛事模型/STEP 版本/01_hengjia_asm.stp`
- Meaning from `模型说明.pdf`: 桁架结构 / full rack assembly
- CAD source units: millimetres
- Tessellation: FreeCAD `MeshPart.meshFromShape`, linear deflection 2.0 mm, angular deflection 0.5 rad
- Imported root assembly bounds: 547.0 × 618.064 × 547.0 mm

The STL is used only as a MuJoCo visual mesh in `sim/render_actual_rack.py`; its
geometry is not reconstructed from the robot pose. The script chooses a rigid
placement so the saved demonstration pose meets the near top corners.
