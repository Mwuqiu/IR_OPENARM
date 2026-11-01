"""Authenticated native Quest input for hardware; fresh boot nonce and replay guard."""
import base64
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import socket
import time
from native_input import QuestAdapter


def credential(path,create=False):
    path=Path(path)
    if create:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as f:
            path.chmod(0o600)
            json.dump({'schema':1,'key_hex':secrets.token_hex(32)},f,indent=2)
    value=json.loads(path.read_text())
    key=value.get('key_hex','')
    if len(key)!=64 or len(bytes.fromhex(key))!=32:raise ValueError('native key must be 32 random bytes')
    return key


def encode(key_hex,nonce,session,sequence,message):
    payload=base64.b64encode(json.dumps(message,separators=(',',':'),allow_nan=False).encode()).decode()
    body=f'{nonce}\n{session}\n{sequence}\n{payload}'
    mac=hmac.new(bytes.fromhex(key_hex),body.encode(),hashlib.sha256).hexdigest()
    return json.dumps(dict(nonce=nonce,session=session,sequence=sequence,payload=payload,mac=mac)).encode()


class Authenticator:
    def __init__(self,key_hex,nonce):
        self.key=bytes.fromhex(key_hex);self.nonce=nonce
        if len(self.key)!=32:raise ValueError('invalid native key')
        self.owner=None;self.last_sequence=-1;self.rejected=0;self.last_arrival=None
        self.valid_hands={'left':False,'right':False}
        self.adapter=QuestAdapter()

    def accept(self,data,peer,now):
        try:
            if len(data)>16384:raise ValueError('oversize')
            row=json.loads(data)
            seq=row['sequence'];session=row['session'];payload=row['payload']
            if type(seq) is not int or not 0<=seq<2**53 or not isinstance(session,str) or not 1<=len(session)<=64:
                raise ValueError('bad identity')
            if row['nonce']!=self.nonce:raise ValueError('old server boot')
            body=f'{self.nonce}\n{session}\n{seq}\n{payload}'.encode()
            expected=hmac.new(self.key,body,hashlib.sha256).hexdigest()
            if not isinstance(row['mac'],str) or not hmac.compare_digest(row['mac'],expected):raise ValueError('bad MAC')
            owner=(peer,session)
            if self.owner is not None and owner!=self.owner:raise ValueError('another sender owns input')
            if seq<=self.last_sequence:raise ValueError('replay')
        except (ValueError,KeyError,TypeError,UnicodeError):
            self.rejected+=1;return 'ignored',None
        # Authenticated malformed/invalid input must release existing tracking.
        self.owner=owner;self.last_sequence=seq
        try:
            message=json.loads(base64.b64decode(payload,validate=True))
            packet=self.adapter.convert(message,now)
            if packet is None:return 'ignored',None
            self.last_arrival=now
            self.valid_hands={s:s in packet['controllers'] for s in ('left','right')}
            packet['session']='native-'+session
            return 'packet',packet
        except (ValueError,KeyError,TypeError,UnicodeError):
            self.valid_hands={'left':False,'right':False};self.last_arrival=None
            return 'loss',None


class SecureNativeReceiver:
    def __init__(self,key_hex,host='127.0.0.1',port=5006):
        self.nonce=secrets.token_hex(16)
        self.auth=Authenticator(key_hex,self.nonce)
        self.socket=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.socket.bind((host,port));self.socket.setblocking(False)
        self.address=self.socket.getsockname()

    def drain(self):
        frames=[]
        for _ in range(120):
            try:data,peer=self.socket.recvfrom(16385)
            except BlockingIOError:return frames
            now=time.monotonic();kind,packet=self.auth.accept(data,peer,now)
            if kind in ('packet','loss'):frames.append((packet,now))
        return [(None,time.monotonic())]

    def export_client(self,path,key_hex,host):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w') as f:
            path.chmod(0o600)
            json.dump(dict(schema=1,host=host,port=self.address[1],key_hex=key_hex,nonce=self.nonce),f,indent=2)
        return path

    def status(self):
        age=None if self.auth.last_arrival is None else time.monotonic()-self.auth.last_arrival
        return dict(authenticated=True,connected=age is not None and age<=.3,age_s=age,rejected=self.auth.rejected,
                    source='native',reference_mode='fixed',tracking_valid=self.auth.valid_hands)

    def close(self):self.socket.close()
