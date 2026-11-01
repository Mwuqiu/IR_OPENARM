# Quest原生输入客户端（工程交付，APK未编译）

> 当前阻塞：Enactic v0.1.0 已安装但出现与官方 issue #616 相同的 IP 键盘超时，无法完成目标地址配置。停止重复重装；优先验证无需系统键盘的连接配置。下面自研客户端已有 connection.json 入口，但仍未构建或在设备运行。详见社区挂脖方案文末的最新核实记录。

> 2026-10-25 路线更新：首次挂脖仿真优先安装 Enactic 已发布的 OpenArm Pose Transmitter APK，不需要先安装 Unity。下载来源、Quest 3S 设置与仿真步骤见 [社区挂脖方案](../docs/Quest3S挂脖方案与安装_20261025.md)。下文为自研签名客户端的备用构建路线，不能把其中的包名、连接 JSON 或密钥步骤套用到社区 APK；社区 APK 尚未在本机头显上验证，也不能直接接入要求签名的真机入口。

用途：不依赖头部位姿的双控制器6DoF输入。戴头显三相机视图继续用现有WebXR；本原生应用主要供颈挂实验，PC网页负责模式按钮。客户端不发送机器人使能/运动动作，只发姿态、追踪有效标志、握把和扳机。服务器仍保留本地确认及全部双臂保护。

本机无Unity/Android SDK/adb，因此这里只交付源代码与构建脚本。已核对Unity包中的相关公开API，但未完成C#编译、APK构建、OpenXR设备启动或离头追踪验证。

## 构建

1. 安装Unity Hub与Unity **2022.3.62f1**，同时安装Android Build Support、SDK/NDK Tools和OpenJDK。
2. 用Unity打开`native/quest-client`，等待Packages恢复。依赖固定为XR Management 4.4.0、OpenXR 1.11.0、Input System 1.7.0。
3. 切Android平台，打开Project Settings → XR Plug-in Management，Android启用OpenXR；在OpenXR设置中启用Meta Quest Support和Oculus Touch Controller Profile。如Unity要求切换输入系统，选Both并重启编辑器；此客户端使用Unity XR InputDevices，不需要另配Input Actions。
4. 关闭GUI编辑器后，在项目根目录构建：

```sh
export UNITY_EDITOR='/Applications/Unity/Hub/Editor/2022.3.62f1/Unity.app/Contents/MacOS/Unity'
sh native/build_quest.sh
```

Linux/Windows修改为实际Unity可执行文件路径。构建脚本自动创建场景、XR Loader、ARM64/IL2CPP配置和Android联网权限；必需功能缺失或构建失败会非零退出。结果`native/quest-client/Builds/OpenArmNative.apk`，日志`native/quest-client/build.log`。若报Android OpenXR settings unavailable，先按第3步初始化并保存设置，再构建；不能把不存在的APK当交付完成。

## 安装与首次连接（先仿真）

在Quest开启开发者模式，USB连接并在头显内允许调试。`adb devices`确认只选中目标设备；多设备用`adb -s SERIAL`。确保Quest与PC同一可信局域网，允许PC UDP 5006及仿真HTTPS 8443/真机8451。`PC_LAN_IP`不是头显IP。

```sh
adb install -r native/quest-client/Builds/OpenArmNative.apk
.venv-sim/bin/python lab_check.py native-key --out config/quest_native.local.json
./sim/run_vr.sh --config sim/vr_neck_config.json --input-source native \
  --native-key config/quest_native.local.json --native-host 0.0.0.0 \
  --native-client-host 192.168.1.100
```

密钥文件只生成一次，已存在时不会覆盖。上面示例IP要改成PC实际局域网IP。服务器启动后生成`sim/.vr-runtime/native-client.json`，包含本次nonce、密钥、地址和端口（文件权限0600，不打印内容）。如果Android目录尚不存在，先启动应用一次创建沙盒，再强制停止：

```sh
adb shell monkey -p org.openarm.questteleop 1
adb shell am force-stop org.openarm.questteleop
adb shell mkdir -p /sdcard/Android/data/org.openarm.questteleop/files
adb push sim/.vr-runtime/native-client.json /sdcard/Android/data/org.openarm.questteleop/files/connection.json
adb shell monkey -p org.openarm.questteleop 1
```

若系统禁止adb写此目录，先确认开发者调试授权、应用已安装且运行过，按该设备的Android沙盒权限解决；不绕过系统安全策略。应用启动时读取一次connection.json，改文件后必须重启应用。

仿真准备姿态完成后，PC网页选VR；先松开双握把，再逐侧握紧移动。检查左手只动左臂，右手只动右臂，前后/左右/上下符合固定机器人参考系；不能在真机上靠大动作猜映射。验证释放、遮挡、应用暂停、网络中断和参考系重置均停止跟随。

## 接真机

先完成实验室手册的零位、TCP、静态保持和自动轨迹。停止仿真服务器，释放UDP 5006，然后：

```sh
./sim/run_vr_real.sh --input-source native --native-key config/quest_native.local.json \
  --native-host 0.0.0.0 --native-client-host 192.168.1.100
adb shell am force-stop org.openarm.questteleop
adb push sim/.vr-real-runtime/native-client.json /sdcard/Android/data/org.openarm.questteleop/files/connection.json
adb shell monkey -p org.openarm.questteleop 1
```

保持在等待本地确认阶段可先推送文件。只有现场人员确认并倒计时后才使能；在PC网页选VR，再松握接管。相机可另传`--cameras config/vr_cameras.local.json`。

每次服务器启动nonce更新，必须重新推送文件；不会恢复旧会话。服务器固定第一个认证客户端的IP/端口和会话，应用重启、网络导致源端口改变后应先停止控制、承托退出服务器，再重启/推送/本地确认。单纯网络短断且同一UDP socket恢复，不自动重入VR。

## 协议与边界

HMAC-SHA256签名内容是UTF-8的`nonce + '\n' + session + '\n' + sequence + '\n' + base64(payload)`，使用32字节随机密钥；外层JSON含nonce/session/sequence/payload/mac。序号递增、nonce每次启动更新、来源绑定。服务器拒绝乱序/重放/无效签名；认证但损坏的负载触发输入丢失。无认证的仿真旧UDP接口只在未提供native-key时保留，真机原生入口强制密钥。

Unity左手坐标系经适配器转为规范右手系；四元数顺序xyzw。isTracked及Position/Rotation追踪位均有效才输出控制器。源时间戳必须推进；参考系重置/恢复会增加epoch并触发重新接管流程。客户端60Hz是请求发送率，不是设备实测保证。服务器使用既有输入超时/失能逻辑。

`Application.runInBackground`及NeverSleep不保证Quest OS离头时允许XR继续。Quest 3S追踪依赖头显摄像头，颈挂可能缩小视野或被身体遮挡；暂停时发无效帧，应用彻底暂停时靠主机超时保持。实际颈挂不稳定就不能把该模式判为可用；需要改变安装方式或采用能独立追踪的设备。禁止把无效/冻结姿态强行标为有效。

本协议不加密姿态；密钥/连接JSON不提交版本库、不贴到聊天或日志。丢失密钥时生成新文件并更新客户端；不要在公开网络暴露输入端口。
