"""Pose batching shared by simulation and hardware; preserve input barriers."""
from .vr_core import pose


def coalesce_inputs(packets):
    output = []
    previous = None
    for packet, received in packets:
        signature = None
        if isinstance(packet, dict) and 'action' not in packet:
            controls = packet.get('controllers')
            if isinstance(controls, dict) and all(isinstance(controls.get(s), dict) for s in ('left', 'right')):
                try:
                    for side in ('left', 'right'): pose(controls[side])
                    signature = (packet.get('session'), packet.get('reference_epoch'),
                                 tuple(controls[s].get('grip') is True for s in ('left', 'right')))
                except (ValueError, TypeError, KeyError): pass
        if signature is not None and signature == previous:
            older = output[-1][0]
            # Only collapse in arrival order when source order also advances.
            # Invalid/missing metadata remains visible to core validation.
            seq, old_seq = packet.get('sequence'), older.get('sequence')
            stamp, old_stamp = packet.get('sample_time_s'), older.get('sample_time_s')
            ordered = (seq is None and old_seq is None or type(seq) is int and type(old_seq) is int and seq > old_seq)
            ordered = ordered and (stamp is None and old_stamp is None or
                type(stamp) in (int, float) and type(old_stamp) in (int, float) and stamp > old_stamp)
            if ordered:
                output[-1] = (packet, received)
            else:
                output.append((packet, received))
        else:
            output.append((packet, received))
        previous = signature
    return output
