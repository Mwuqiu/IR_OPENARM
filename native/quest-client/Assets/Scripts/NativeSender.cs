using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using UnityEngine;
using UnityEngine.XR;

public sealed class NativeSender : MonoBehaviour
{
    [Serializable] public class Connection { public int schema; public string host; public int port; public string key_hex; public string nonce; }
    [Serializable] public class Pose { public float x,y,z,qx,qy,qz,qw=1; }
    [Serializable] public class Frame {
        public double t; public int v,vl,vr,reference_epoch;
        public Pose lc=new Pose(),rc=new Pose(); public float lt,rt,lg,rg;
    }
    [Serializable] public class Envelope { public string nonce,session,payload,mac; public long sequence; }
    UdpClient socket; byte[] key; Connection config;
    string session=Guid.NewGuid().ToString("N"); long sequence; int epoch;
    double nextSend; bool paused; string message="Waiting for connection.json";
    readonly List<XRInputSubsystem> subsystems=new List<XRInputSubsystem>();
    HMACSHA256 signer;

    void Start() {
        Application.runInBackground=true; Screen.sleepTimeout=SleepTimeout.NeverSleep;
        try {
            config=JsonUtility.FromJson<Connection>(File.ReadAllText(Path.Combine(Application.persistentDataPath,"connection.json")));
            if(config==null || config.schema!=1 || String.IsNullOrWhiteSpace(config.host) || config.port<1 || config.port>65535 || String.IsNullOrEmpty(config.key_hex) || config.key_hex.Length!=64 || String.IsNullOrEmpty(config.nonce) || config.nonce.Length!=32)
                throw new Exception("Invalid connection file");
            Hex(config.nonce); key=Hex(config.key_hex); signer=new HMACSHA256(key);
            socket=new UdpClient(); socket.Connect(config.host,config.port); socket.Client.Blocking=false;
            SubsystemManager.GetInstances(subsystems);
            foreach(var s in subsystems) { s.trackingOriginUpdated+=OriginChanged; s.TrySetTrackingOriginMode(TrackingOriginModeFlags.Floor); }
            message="Native input ready. Robot enable/VR mode is controlled on the PC.\nRelease both grips before clutching. Invalid tracking releases control.";
        } catch(Exception e) {
            socket?.Close();socket=null;signer?.Dispose();signer=null;
            if(key!=null) Array.Clear(key,0,key.Length);
            message="Not streaming: "+e.GetType().Name+". Check connection.json."; Debug.LogError(message);
        }
    }
    void OriginChanged(XRInputSubsystem subsystem) { epoch++; }
    static byte[] Hex(string value) {
        var result=new byte[value.Length/2];
        for(int i=0;i<result.Length;i++) result[i]=Convert.ToByte(value.Substring(i*2,2),16);
        return result;
    }
    static string ToHex(byte[] bytes) { return BitConverter.ToString(bytes).Replace("-","").ToLowerInvariant(); }
    static bool Read(XRNode node,Pose pose,out float trigger,out float grip) {
        trigger=grip=0; var d=InputDevices.GetDeviceAtXRNode(node);
        bool tracked; InputTrackingState state; Vector3 p; Quaternion q;
        if(!d.isValid || !d.TryGetFeatureValue(CommonUsages.isTracked,out tracked) || !tracked ||
           !d.TryGetFeatureValue(CommonUsages.trackingState,out state) ||
           (state&(InputTrackingState.Position|InputTrackingState.Rotation))!=(InputTrackingState.Position|InputTrackingState.Rotation) ||
           !d.TryGetFeatureValue(CommonUsages.devicePosition,out p) || !d.TryGetFeatureValue(CommonUsages.deviceRotation,out q)) return false;
        if(float.IsNaN(p.x+p.y+p.z+q.x+q.y+q.z+q.w) || float.IsInfinity(p.x+p.y+p.z+q.x+q.y+q.z+q.w)) return false;
        d.TryGetFeatureValue(CommonUsages.trigger,out trigger); d.TryGetFeatureValue(CommonUsages.grip,out grip);
        pose.x=p.x;pose.y=p.y;pose.z=p.z;pose.qx=q.x;pose.qy=q.y;pose.qz=q.z;pose.qw=q.w;
        trigger=Mathf.Clamp01(trigger);grip=Mathf.Clamp01(grip);return true;
    }
    void Update() {
        double now=Time.realtimeSinceStartupAsDouble;
        if(now<nextSend || socket==null) return;
        nextSend=now+1.0/60.0; Send(paused);
    }
    void Send(bool invalid) {
        if(socket==null || signer==null) return;
        var f=new Frame {t=Time.realtimeSinceStartupAsDouble,reference_epoch=epoch,v=invalid?2:0};
        f.vl=Read(XRNode.LeftHand,f.lc,out f.lt,out f.lg)&&!invalid?0:2;
        f.vr=Read(XRNode.RightHand,f.rc,out f.rt,out f.rg)&&!invalid?0:2;
        string payload=Convert.ToBase64String(Encoding.UTF8.GetBytes(JsonUtility.ToJson(f)));
        long seq=sequence++;
        string body=config.nonce+"\n"+session+"\n"+seq.ToString(System.Globalization.CultureInfo.InvariantCulture)+"\n"+payload;
        var e=new Envelope {nonce=config.nonce,session=session,sequence=seq,payload=payload,mac=ToHex(signer.ComputeHash(Encoding.UTF8.GetBytes(body)))};
        byte[] data=Encoding.UTF8.GetBytes(JsonUtility.ToJson(e));
        try {socket.Send(data,data.Length);} catch(SocketException) { /* No queued replay: host timeout holds robot. */ }
    }
    void OnApplicationPause(bool value) { paused=value; if(value) Send(true); else epoch++; }
    void OnDisable() { Send(true); }
    void OnDestroy() {
        Send(true); foreach(var s in subsystems) s.trackingOriginUpdated-=OriginChanged;
        socket?.Close(); signer?.Dispose(); if(key!=null) Array.Clear(key,0,key.Length);
    }
    void OnGUI() { GUI.Label(new Rect(20,20,1000,160),message); }
}
