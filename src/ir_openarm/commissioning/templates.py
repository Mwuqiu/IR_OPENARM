"""Incomplete physical measurement forms; no fabricated measurements."""
from .evidence import context


def template(kind,side,tool_id):
    common=dict(independent_measurement=True,measurement_method='REPLACE_WITH_INDEPENDENT_INSTRUMENT_AND_DATUM')
    if kind=='zero-check':
        sample=dict(common,encoder_joint_rad=[None]*7,measured_joint_rad=[None]*7);count=8
    elif kind=='tcp-check':
        sample=dict(common,coordinate_frame='robot_base',fk_tcp_m=[None]*3,measured_tcp_m=[None]*3);count=8
    elif kind=='orientation':
        sample=dict(common,coordinate_frame='robot_base',flange_rotation=[[None]*3 for _ in range(3)],
                    measured_tool_rotation=[[None]*3 for _ in range(3)]);count=8
    elif kind=='frame-fit':
        sample=dict(common,external_point_m=[None]*3,robot_base_point_m=[None]*3);count=12
    else:raise ValueError('unsupported measurement form')
    import copy
    return dict(schema=1,backend='hardware',side=side,tool_id=tool_id,context=context(),
                note='INCOMPLETE FORM: replace every null using physical measurements. Radians/meters; rotations map local vectors into robot_base. This form is NOT evidence of a passed test.',
                samples=[copy.deepcopy(sample) for _ in range(count)])
