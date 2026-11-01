"""Hardware input ownership and camera-loss barrier, evaluated before CAN writes."""
def route(browser_packets, native_packets, mode, camera_ready, tick):
    packets=list(browser_packets)
    if native_packets is not None:
        packets=[(p,t) for p,t in packets if isinstance(p,dict) and 'action' in p]
        packets+=native_packets
        packets.sort(key=lambda x:x[1])
    if camera_ready is False and (mode=='vr' or any(isinstance(p,dict) and p.get('action')=='vr' for p,t in packets)):
        packets.append((None,tick))
    return packets
