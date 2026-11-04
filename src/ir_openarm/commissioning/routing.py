"""Hardware camera-loss barrier, evaluated before CAN writes."""
def route(browser_packets, mode, camera_ready, tick):
    packets=list(browser_packets)
    if camera_ready is False and (mode=='vr' or any(isinstance(p,dict) and p.get('action')=='vr' for p,t in packets)):
        packets.append((None,tick))
    return packets
