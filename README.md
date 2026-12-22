# RM 视觉：红绿灯与数字识别（MaixCAM Lite / C++）

萝卜杯校内赛视觉组项目：**识别 8×8 点阵屏号码牌数字 1/2/3** 和 **隧道红绿灯颜色**，通过串口把结果发给主控（STM32）。

## 功能

- 数字 1/2/3：实拍模板匹配，7 帧 4 票锁定
- 红绿灯：红 / 绿 / 黄
- 串口输出：固定 7 字节协议
- 开机自启 + 守护进程（崩了自动重启）

## 硬件 / 环境

| 项目 | 值 |
|---|---|
| 主控板 | SiPEED MaixCAM Lite（RISC-V，2 核） |
| 开发框架 | MaixCDK（C++）+ OpenCV（opencv-mobile） |
| 摄像头 | 960×540，手动曝光 1500 µs、增益 20 |
| 串口 | `/dev/ttyS0`，115200，8N1 |

## 文件结构

```
.
├── main.cpp                 主程序：数字识别 + 红绿灯识别 + 串口 + 自启守护
├── templates/
│   ├── t1.bin               数字 1 模板（64×64 灰度，4096 字节）
│   ├── t2.bin               数字 2 模板
│   └── t3.bin               数字 3 模板
└── scripts/
    ├── watch.sh             守护脚本：循环运行 rm_vision，崩了自动重启
    └── S99rmvision.sh       init.d 开机自启脚本
```

## 编译（MaixCDK 交叉编译）

```bash
# 设备上（或交叉编译环境）
cd /root/maixcdk/rm_vision
cp main.cpp main/src/main.cpp
maixcdk build -p maixcam
# 产物：build/rm_vision
```

> 依赖：MaixCDK 工程需开启 `vision`、`peripheral`、`opencv` 组件。

## 部署

```bash
# 二进制放到 /root/rm_vision_release/（连同设备上的 dl_lib 运行库）
# 模板放到 /root/（程序里的路径是 /root/t1.bin 等）
scp rm_vision            root@<设备IP>:/root/rm_vision_release/
scp templates/t*.bin     root@<设备IP>:/root/
scp scripts/watch.sh     root@<设备IP>:/root/rm_vision_release/
```

运行：

```bash
cd /root/rm_vision_release && nohup ./watch.sh >/dev/null 2>&1 &
```

停止：`killall watch.sh rm_vision`

临时禁止自启：`touch /root/no_autostart`（自启脚本可自行加这个判断）

## 串口协议

每帧固定 7 字节：

```
FF AA 01 <digit> <light> 0D 0A
```

| 字节 | 含义 |
|---|---|
| 4 | digit：0 未识别 / 1 / 2 / 3 |
| 5 | light：0 无 / 1 红 / 2 绿 / 3 黄 |

没识别也照发（digit=0），主控按固定格式解析。

## 算法

### 数字识别（`classifyShape`）

```
V > 245（LED 白芯）→ 闭运算 5×5 → 最大轮廓 → 外接框
→ 裁剪 → 缩到 64×64 → 和三个模板做 TM_CCOEFF_NORMED
→ score ≥ 0.55 且 margin ≥ 0.04 才输出，否则输出 0
```

- 每 5 帧算一次；7 帧 4 票锁定；锁定后不再算数字
- 找不到红色牌（`cropTarget` 返回空）直接判 0，避免强光误认

### 红绿灯（`lightFromBlobs`）

- 在 320×180 缩小图上做
- 三张掩膜：
  - 红：H 0~15 或 160~180 **或** BGR 红盒子 `(0,0,100)~(70,70,255)`
  - 绿：H 35~98，S≥50，V≥150
  - 黄：H 13~34，S≥80，V≥150
- 开运算 3×3 去噪；**只有绿色**做 5×5 闭运算（绿灯光晕碎，红黄不需要）
- 筛选：面积 ≥0.3%、圆度 ≥0.40、填充率 ≤0.86、平均 V ≥150
- 三色比面积取最大；**能认出数字时把红灯结果压掉**（数字牌的红光晕会被误判成红灯）

## 实测性能

| 项目 | 值 |
|---|---|
| 分辨率 | 960×540 |
| 帧率 | 约 10 fps |
| CPU 负载 | 2~3 |
| 数字 score / margin | 1: 58~81/24~38；2: 81~91/35~47；3: 72~74/17~19 |

## 调参入口

| 想改什么 | 位置 |
|---|---|
| 相机分辨率 | `maix::camera::Camera cam(960, 540, ...)` |
| 曝光 / 增益 | `cam.exposure(1500)`、`cam.gain(20)` |
| 红绿灯色相/饱和度门槛 | `lightFromBlobs` 里的 `inRange` |
| 红灯通道判据 | `redLightMask` |
| 灯 / 数字刷新频率 | `frames % 2`、`frames % 5` |
| 数字判定门槛 | `classifyShape` 里 `best >= 0.55`、`margin >= 0.04` |
| 无屏设备显示 | 默认关闭；`RV_DISPLAY=1` 可开启（会降低帧率） |

## 已知问题

- 换场地/换灯光后需按现场重新确认阈值（可先抓 `/tmp/cv_see.jpg` 量实际 H/S/V）
- 灯色切换瞬间会短暂 `light=0`（1~3 帧），属正常
- 模板路径写死为 `/root/t1.bin`，换路径要改 `loadShapeTemplates()`
- 无屏幕设备开显示会把帧率压到约 5 fps，比赛建议关闭
