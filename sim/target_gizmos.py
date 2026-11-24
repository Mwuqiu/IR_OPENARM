"""RGB TCP target handles and VR command frames, shared by viewers/renders."""
import numpy as np
import mujoco

COLORS = np.array([[1., .16, .12, 1.], [.15, .95, .3, 1.], [.2, .5, 1., 1.]])


def _pose(value):
    """Normalize either a ``(position, rotation)`` tuple or a logged pose."""
    if value is None:
        return None
    try:
        if isinstance(value, dict):
            position, rotation = value['p'], value['r']
        else:
            position, rotation = value
        position = np.asarray(position, dtype=float)
        rotation = np.asarray(rotation, dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if position.shape != (3,) or rotation.size != 9:
        return None
    rotation = rotation.reshape(3, 3)
    if not np.isfinite(position).all() or not np.isfinite(rotation).all():
        return None
    return position, rotation


def _add(scene, kind, size, position, color, label=''):
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.asarray(size), np.asarray(position),
                        np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
    geom.label = label
    scene.ngeom += 1
    return geom


def _axes(scene, position, rotation, length, dim):
    for axis, color in enumerate(COLORS):
        shade = color.copy()
        if dim:
            shade[:3] *= .4
        geom = _add(scene, mujoco.mjtGeom.mjGEOM_ARROW, [.004] * 3,
                    position, shade)
        if geom is not None:
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW,
                                 .003 if dim else .006, position,
                                 position + rotation[:, axis] * length)


def draw_vr_command(scene, poses, actual):
    """Draw intent frames and measured TCP frames for engaged VR arms.

    ``poses`` maps ``left``/``right`` to the compact logged ``{'p', 'r'}``
    form (or the kinematics ``(p, r)`` form). ``actual`` maps each side to
    its measured ``(p, r)`` TCP.  Each valid command contributes three bright
    long RGB arrows, a small sphere, a label, and three dim short arrows.
    """
    for side in ('left', 'right'):
        command = _pose(poses.get(side) if poses is not None else None)
        measured = _pose(actual.get(side) if actual is not None else None)
        if command is None or measured is None:
            continue
        position, rotation = command
        measured_position, measured_rotation = measured
        _axes(scene, measured_position, measured_rotation, .06, dim=True)
        _axes(scene, position, rotation, .12, dim=False)
        _add(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [.012] * 3, position,
             [.2, .9, 1., .85])
        _add(scene, mujoco.mjtGeom.mjGEOM_LABEL,
             [.001] * 3, position + np.array([0., 0., .15]),
             [.2, 1., 1., 1.], side[0].upper() + ' VR')


def draw_targets(scene, sim, clear=False):
    if clear:
        scene.ngeom = 0
    if not hasattr(sim, 'preview_targets'):
        return

    for side, (p, r) in sim.preview_targets.items():
        actual_p, actual_r = sim.tcp(side)
        for origin, rotation, length, dim in [(actual_p, actual_r, .055, True), (p, r, .13, False)]:
            for axis, color in enumerate(COLORS):
                shade = color.copy()
                if dim:
                    shade[:3] *= .4
                geom = _add(scene, mujoco.mjtGeom.mjGEOM_ARROW, [.004]*3, origin, shade)
                if geom is not None:
                    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .003 if dim else .006,
                                         origin, origin+rotation[:, axis]*length)
        valid = (sim.target_checks[side]['accepted'] if hasattr(sim, 'target_checks') else
                 sim.validated_revision == sim.preview_revision and sim.preview_validation.get('accepted'))
        color = [1., .75, .2, 1.] if valid else [1., .25, .45, 1.]
        _add(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [.009]*3, p, color)
        # Offset labels above the handles: text at the origin hides all three axes.
        label = side.upper()+('' if valid else ' ?')
        _add(scene, mujoco.mjtGeom.mjGEOM_LABEL, [.001]*3, p+np.array([0,0,.18]), color, label)
