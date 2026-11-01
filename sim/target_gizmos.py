"""RGB TCP target handles, shared by the viewer and offline renders."""
import numpy as np
import mujoco

COLORS = np.array([[1., .16, .12, 1.], [.15, .95, .3, 1.], [.2, .5, 1., 1.]])


def draw_targets(scene, sim, clear=False):
    if clear:
        scene.ngeom = 0
    if not hasattr(sim, 'preview_targets'):
        return

    def add(kind, size, position, color, label=''):
        if scene.ngeom >= scene.maxgeom:
            return None
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.asarray(size), np.asarray(position), np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
        geom.label = label
        scene.ngeom += 1
        return geom

    for side, (p, r) in sim.preview_targets.items():
        actual_p, actual_r = sim.tcp(side)
        for origin, rotation, length, dim in [(actual_p, actual_r, .055, True), (p, r, .13, False)]:
            for axis, color in enumerate(COLORS):
                shade = color.copy()
                if dim:
                    shade[:3] *= .4
                geom = add(mujoco.mjtGeom.mjGEOM_ARROW, [.004]*3, origin, shade)
                if geom is not None:
                    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .003 if dim else .006,
                                         origin, origin+rotation[:, axis]*length)
        valid = (sim.target_checks[side]['accepted'] if hasattr(sim, 'target_checks') else
                 sim.validated_revision == sim.preview_revision and sim.preview_validation.get('accepted'))
        color = [1., .75, .2, 1.] if valid else [1., .25, .45, 1.]
        add(mujoco.mjtGeom.mjGEOM_SPHERE, [.009]*3, p, color)
        # Offset labels above the handles: text at the origin hides all three axes.
        label = side.upper()+('' if valid else ' ?')
        add(mujoco.mjtGeom.mjGEOM_LABEL, [.001]*3, p+np.array([0,0,.18]), color, label)
