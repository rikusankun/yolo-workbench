# 独立 YOLO 工作台

从 `燕云卡刀软件` 里抽出来的 YOLO 部分，单独成工程。不再依赖任何游戏项目的代码，
以后做炫舞、燕云、或者其他识别任务，都在这一个目录里加数据、训模型、跑推理。

## 目录

```
YOLO/
├─ .venv/            现成的 Python 环境（torch cu128 + ultralytics）
├─ src/myyolo/       全部代码：cli.py 命令行，gui.py 桌面窗口，win.py 找窗口
├─ weights/          权重文件放这里
│  ├─ yolo26n.pt     官方预训练底座
│  └─ demo-best.pt   从燕云项目搬来的示例权重（只认 warn / dodge）
├─ datasets/         数据集放这里，每个数据集一个子目录
├─ runs/             训练产物（曲线、混淆矩阵、best.pt）
├─ outputs/          推理结果
├─ 启动桌面版.bat    双击就能开桌面版
├─ yolo.ps1          启动器
└─ setup.ps1         只有换机器时才需要，重装环境用
```

## 桌面版（推荐日常用这个）

双击 `启动桌面版.bat`，弹出一个中文窗口：

- 上一行 **看哪里**：下拉里直接列出当前所有打开的窗口（显示 `[进程名] 标题 宽x高`），点「刷新窗口」重新扫；也可以切到「全屏 / 摄像头 / 视频文件」。
- 下一行 **怎么看**：权重、置信度滑块、推理尺寸、设备（显卡 0 / CPU）、**帧率**、**区域**、**抓屏引擎**。
- 中间是**带框的实时画面**，右边是**识别结果表**，底部实时显示 `分辨率 ｜ 实际/目标 fps ｜ 抓屏毫秒 ｜ 推理毫秒 ｜ 检测框数`。
- 「截图」把当前画面存到 `outputs\gui_时间.png`。
- 按 **F9** 开始 / 停止，不用点按钮。

### 帧率（60 / 30 / 20 / 15 / 不限制）

控制**每秒处理多少帧**。默认 60。

- 想看清快速移动的东西（音符、特效、飞行道具）用 **60**；
- 只做慢速场景、想让显卡省点劲用 **30**；
- 「不限制」= 有多少算多少，通常比 60 档还高一点，因为它不等节拍。

实测（RTX 3050 6G，yolo26n，imgsz 640，全屏 1080p）：

| 目标 | 实测 | 抓屏 | 推理 |
|---|---|---|---|
| 60 | 35–43 fps | 3.4 ms | 15.7 ms |
| 30 | **30.0 fps**（精准） | 3.4 ms | 15.5 ms |
| 不限制 | 42 fps | 3.4 ms | 15.7 ms |

60 档上不到 60，卡的不是抓屏（才 3.4ms），而是**模型推理一帧 15ms 左右**，也就是这套 26n+640 的物理上限约 42fps。真想更高：把「尺寸」降到 480 或换 `yolov8n`（本机实测快约 3ms/帧）。

### 抓屏引擎（高速 DXGI / 兼容 mss）

- **高速（DXGI）**：走 Windows 桌面复制接口，抓 1080p 一帧只要 **3.4 ms**，默认用这个。
- **兼容（mss）**：老办法，一帧约 **16–29 ms**。DXGI 在你机器上出问题（黑屏、报错、多显卡/远程桌面）时再切它。

同样一段画面，两个引擎的差距直接决定能不能跑到 30fps 以上：mss 光抓屏就吃掉 29ms，30 档只能跑到 19fps；换 DXGI 后抓屏降到 3.4ms，30 档才真正稳在 30.0。

高速档底层现在走 **BetterCam**（DXCam 的活跃分支，修掉了切换分辨率就崩的老问题），不可用时自动回退 DXCam，再不行才落到 mss。

### 识别区域（只盯一块）

下拉「区域」可把识别范围缩到画面中间一块，**越小的区域，无关的东西越少、误检越低**，抓图也更快。

| 选项 | 含义 |
|---|---|
| 整个画面 | 全都看（默认） |
| 中间 60% / 中间 40% | 只看中心一块，适合目标总在屏幕中央的场景 |
| 下半屏 | 只看屏幕下半部分 |
| 自定义… | 点一下会盖一层半透明罩子，按住鼠标拖一个框，只识别框里那块 |

实测同一段视频：整画面 12.2 fps → 中间 40% 区域 28.4 fps，画面从 854×384 缩到 341×153。

### 识别结果面板

右侧表格实时列出每个框的 **类别 / 置信度 / 左上角坐标 / 宽×高**，最多显示 20 条。没检出目标时表格立刻清空，不会留着上一帧的旧数据骗人。

### 边跑边攒训练图

勾上右下角「边跑边攒训练图」，识别到目标时会把**没画框的原图** + **YOLO 格式的粗标注**存进：

```
datasets/inbox/
├─ images/s_20261228_055644_924.jpg
└─ labels/s_20261228_055644_924.txt     ← 0 0.482607 0.482397 0.165432 0.361860
```

每秒最多存一张，避免刷爆硬盘。这些图是**拿现有模型自动打的标，属于粗标**，训练前得过一遍人工修正；但它能把"从零开始标几千张"变成"改几百张"，是拿自己画面喂自己模型的起点。

### 记住上次的设置

选过的窗口、权重、置信度、尺寸、设备、帧率、引擎、区域、攒图开关都会写进工程根的 `config.json`，下次打开直接接着上次来。

### 快捷键

窗口开着的时候按 **F9** 可以直接开始 / 停止，不用去点按钮（游戏窗口在最前面时也有效）。

命令行启动也行：

```powershell
.\yolo.ps1 gui                          # 开窗，手动选
.\yolo.ps1 gui --window 传统模式        # 开窗并预选标题含「传统模式」的窗口
.\yolo.ps1 gui --window 传统模式 --autostart   # 开窗后自动开始
.\yolo.ps1 gui --fps 30                 # 开窗时帧率默认落在 30 档
```

注意：它抓的是**屏幕上的实际像素**，目标窗口被别的窗口盖住就抓不到内容 —— 所以运行时要让目标窗口保持在最前面。


## 常用命令

在工程目录下执行（PowerShell）：

```powershell
.\yolo.ps1 check                      # 看 torch / CUDA / 显存 / 现有权重
.\yolo.ps1 gui                        # 桌面版窗口（选窗口实时看检测）
.\yolo.ps1 windows                    # 只列出当前可识别的窗口
.\yolo.ps1 predict --source .\a.jpg   # 单图出框
.\yolo.ps1 predict --source .\v.mp4   # 视频出框，结果在 outputs\pred
.\yolo.ps1 bench --source .\v.mp4     # 测单帧推理耗时 p50 / p95
.\yolo.ps1 train --data .\datasets\my\data.yaml --epochs 60
.\yolo.ps1 val --data .\datasets\my\data.yaml
.\yolo.ps1 export --format onnx       # 导出 onnx 给网页/嵌入式用
.\yolo.ps1 demo                       # 打开摄像头实时看
.\yolo.ps1 demo --source .\v.mp4      # 播视频实时看
```

参数都能覆盖：`--weights`、`--conf`、`--imgsz`、`--device`（`0` 是 GPU，`cpu` 是 CPU）。

## 训练自己的模型

1. 准备数据集，按标���工具的导出格式放好：

```
datasets/my/
├─ images/
│  ├─ train/   xxx.jpg
│  └─ val/     yyy.jpg
├─ labels/
│  ├─ train/   xxx.txt
│  └─ val/     yyy.txt
└─ data.yaml
```

`data.yaml`：

```yaml
path: ./datasets/my
train: images/train
val: images/val
names:
  0: arrow_up
  1: arrow_down
  2: ball
```

2. 训练，权重落在 `runs\<name>\weights\best.pt`，同时复制一份到 `weights\<name>-best.pt`：

```powershell
.\yolo.ps1 train --data .\datasets\my\data.yaml --epochs 60 --batch 8 --imgsz 640
```

3. 用验证集看分数：

```powershell
.\yolo.ps1 val --data .\datasets\my\data.yaml --weights .\weights\exp-best.pt
```

## 和原项目的区别

- 原来 YOLO 代码埋在 `燕云卡刀软件\src\yysls\yolo.py`，命令是 `yysls-yolo`，夹在一堆战斗逻辑里。
- 现在只有 `myyolo check / train / val / predict / bench / export / demo`，跟游戏无关。
- 原项目没有改动，两边互不影响；示例权重是复制过来的，改这边不会影响燕云那边。

## 已知坑

- 搬过来的 `.venv` 里 `Scripts\pip.exe` 这类启动器可能报路径错，用 `python -m pip` 代替。
- `demo` / `gui` 需要能弹窗的桌面环境；远程/无桌面会话下会失败，改用 `predict` 出文件。
- 显存 6 GB 的卡，训练把 `--batch` 压到 4~8、`--imgsz` 640 比较稳。
- 用 `pythonw.exe`（无黑窗）启动时 stdout 是空的，某些库一 print 就崩；`cli.main()` 里已兜底成 devnull，别删那段。
- `.bat` 里写中文会被 cmd 的错误编码破坏语法，所以启动脚本故意全用英文。
- DXGI 的桌面复制资源如果在 Python 正常退出时被析构，会触发 `0xC0000005`（窗口已经关了，但任务栏可能弹「程序已停止工作」）。所以 `gui.run()` 关窗前会 `release()` 掉 dxcam 对象再 `os._exit`，那段别删。
