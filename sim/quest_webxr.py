"""Start the paired Quest WebXR input page over the already authorized USB link.

Runs on the web server's async loop, never in the hardware control thread.
No robot commands, fabricated poses, or relaxation of XR tracking validity.
"""
import asyncio
import http.client
import json
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request

from websockets.asyncio.client import connect


class QuestWebXR:
    def __init__(self, port, pairing_code, serial=None, debug_port=9223, tunnel_port=None):
        self.port=port;self.pairing_code=pairing_code;self.serial=serial;self.debug_port=debug_port
        self.tunnel_port=tunnel_port or port+9
        # Every VIEW intent spawns a new browser task, so a retry that fires it
        # while the browser is alive restarts the page in a loop. Only launch
        # when the browser is not running, and at most once per launch window.
        self.launch_interval_s=30.
        self.last_launch=None

    async def adb(self,*args):
        # The Developer Hub app was renamed (Quest -> VR); accept either bundle.
        candidates=[shutil.which('adb')]+[f'/Applications/Meta {n} Developer Hub.app/Contents/Resources/bin/adb' for n in ('VR','Quest')]
        binary=next((c for c in candidates if c and Path(c).is_file()),None)
        if binary is None:raise RuntimeError('找不到 adb，请先连接 Quest USB 调试。')
        cmd=[binary]+(['-s',self.serial] if self.serial else [])+list(args)
        proc=await asyncio.create_subprocess_exec(*cmd,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
        try:out,err=await asyncio.wait_for(proc.communicate(),8)
        except asyncio.TimeoutError:
            proc.kill();await proc.communicate();raise RuntimeError('Quest USB 命令超时。')
        except asyncio.CancelledError:
            proc.kill();await proc.communicate();raise
        if proc.returncode:raise RuntimeError('Quest USB 未连接或未授权：'+err.decode(errors='replace')[:180])
        return out.decode(errors='replace')

    async def http(self,path,method='GET'):
        def request():
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req=urllib.request.Request(f'http://127.0.0.1:{self.debug_port}'+path,method=method)
            with opener.open(req,timeout=4) as response:return json.load(response)
        return await asyncio.to_thread(request)

    async def targets(self):
        """DevTools page list, or None when the browser is not running."""
        try:return await self.http('/json/list')
        except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException):return None

    async def launch(self,url):
        """Start the browser on url. Only called when DevTools is unreachable."""
        now=time.monotonic()
        if self.last_launch is not None and now-self.last_launch<self.launch_interval_s:
            raise RuntimeError('Quest 浏览器正在启动，等待其就绪。')
        self.last_launch=now
        await self.adb('shell','am','start','-a','android.intent.action.VIEW','-d',url)
        for _ in range(60):
            await asyncio.sleep(.25)
            targets=await self.targets()
            page=next((t for t in targets or [] if t.get('type')=='page'),None)
            if page is not None:return page
        raise RuntimeError('Quest 浏览器未能启动（无响应或未授权调试）。')

    async def start(self):
        await self.adb('reverse',f'tcp:{self.port}',f'tcp:{self.port}')
        if self.tunnel_port and self.tunnel_port!=self.port:
            await self.adb('reverse',f'tcp:{self.tunnel_port}',f'tcp:{self.tunnel_port}')
        await self.adb('forward',f'tcp:{self.debug_port}','localabstract:chrome_devtools_remote')
        scheme='https' if self.tunnel_port==self.port else 'http'
        url=f'{scheme}://127.0.0.1:{self.tunnel_port}/?input=1'
        if self.pairing_code:url+=f'#pair={self.pairing_code}'
        targets=await self.targets()
        if targets is None:
            target=await self.launch(url)
        else:
            pages=[t for t in targets if t.get('type')=='page']
            # Prefer our page; otherwise reuse any open tab (navigated below)
            # rather than spawning a new browser task.
            target=next((t for t in pages if urllib.parse.urlsplit(t.get('url','')).netloc==f'127.0.0.1:{self.tunnel_port}'),None) or (pages[0] if pages else None)
            if target is None:target=await self.launch(url)
        async with connect(target['webSocketDebuggerUrl'],proxy=None,open_timeout=4) as ws:
            sequence=0
            async def call(method,params):
                nonlocal sequence
                sequence+=1;ident=sequence
                await ws.send(json.dumps({'id':ident,'method':method,'params':params}))
                while True:
                    row=json.loads(await asyncio.wait_for(ws.recv(),10))
                    if row.get('id')==ident:
                        if 'error' in row or 'exceptionDetails' in row.get('result',{}):raise RuntimeError('Quest 网页启动失败：'+str(row)[:250])
                        return row.get('result',{})
            if target.get('url')!=url:await call('Page.navigate',{'url':url})
            ready=False
            for _ in range(30):
                result=await call('Runtime.evaluate',{'expression':"typeof enter!=='undefined'&&typeof inputOnly!=='undefined'&&inputOnly&&typeof fresh==='function'&&fresh()",'returnByValue':True})
                if result.get('result',{}).get('value') is True:ready=True;break
                await asyncio.sleep(.1)
            if not ready:raise RuntimeError('Quest 采集页尚未连接，请检查 USB、网页证书及配对。')
            result=await call('Runtime.evaluate',{'expression':"(async()=>{if(!session)await enter.onclick();return {active:!!session,visibility:session?.visibilityState,message:document.querySelector('#view-help')?.textContent};})()",'userGesture':True,'awaitPromise':True,'returnByValue':True})
            state=result.get('result',{}).get('value',{})
            if not state.get('active'):raise RuntimeError(state.get('message') or 'Quest 未能启动 XR 采集。')
            return {'active':True,'visibility':state.get('visibility'),'message':'XR 采集已启动；校准状态及左右手柄追踪见下方。'}
