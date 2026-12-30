# 黑猫 · 五更琉璃 3D 手办精修模型与交互展柜

基于五视图参考图通过 **Tripo3D H3.1** 生成高精度初模，并在 **Blender 5.3.0** 中完成曲面光顺、3D 玫瑰花与哥特风手办底座建模、4K/2K 分区贴图重绘与全身 10 区域去溢色（De-bleed）精修的 3D 手办资产与 Three.js 交互展柜。

> 🌐 **在线 3D 交互展柜 (GitHub Pages)**：
> https://litgalire123-blip.github.io/kuroneko-3d-figurine/

## 资产规格

| 项目 | 详情 |
| --- | --- |
| 最终导出模型 | `web/assets/kuroneko_refined.glb`（15,848,208 字节，glTF 2.0 二进制） |
| Blender 精修工程 | `blender/kuroneko_refined.blend`（16,772,583 字节，已打包 4K/2K 贴图与 2K Cycles AO） |
| 网格面数 | 212,847 Triangles · 144,850 Vertices（保留原始雕刻与姿态 + 玫瑰底层凸起压平 + 底座 35° 锐边分组） |
| 材质结构 | 双主 PBR 材质：`Mat_Face`（2,574 面 2K 移印级五官 + 2K Cycles AO）+ `Mat_Body_4K`（4K 参考图色盘校正/去溢色漫反射 + 2K Cycles AO/ORM + 2K 无损法线） |
| 附加精细件 | 3D 立体丝绒深红玫瑰（1K 径向渐变 + 花瓣 AO + 深红丝绒 Sheen）+ 零 N-gon 哥特洛丽塔收藏级底座 |

## 网页展柜特性

- 6 组预设机位（正面 / 右前 3/4 / 左侧 / 背面 / 面部特写 / 重置视角）与平滑缓动过渡
- 3 套展柜灯光氛围（展柜柔光 / 午夜霓虹 / 暖阳自然）+ 实时曝光滑块
- 自动旋转、底座显隐、线框检视、氛围光尘开关
- 内置原始五视图参考抽屉与一键下载 `.glb` 模型按钮

## 目录结构

```text
.
├── index.html                      # GitHub Pages 根入口（自动跳转至 ./web/）
├── web/
│   ├── index.html                  # 3D 交互展柜页面
│   ├── style.css                   # 展柜 HUD 样式
│   └── assets/
│       ├── kuroneko_refined.glb    # 最终精修 3D 手办模型（15,848,208 字节）
│       ├── viewer.bundle.js        # Three.js 展柜打包脚本
│       └── refs/                   # 五视图原图参考
├── web_src/                        # Three.js 前端源码与 esbuild 打包配置
├── blender/
│   └── kuroneko_refined.blend      # Blender 5.3.0 精修工程（含打包贴图）
├── scripts/                        # 3D 生成、4K 贴图精修、全身去溢色与校验脚本
└── refs/                           # 原始五视图参考图
```

## 本地预览

本地已生成 `web/assets/model-data.js` 时，可直接双击 `web/index.html`。该离线副本不入库。仅有 GLB 时请运行本地 HTTP 服务。

```bash
python -m http.server 8765 --directory web
# 浏览器打开 http://localhost:8765/
```

## v4.0 本地复现与验收

保留 v3 造型、姿势、玫瑰位置和配色。修正 3 处绕序，重建底座双环，移除底座 UV。下颌锐角从 18 处降至 4 处。局部修补发丝、指尖、裙摆和袖口，按材质重建法线与粗糙度。身体和面部同步烘焙 2K Cycles AO，连续皮肤边界的 AO 差值中位数从 0.194118 降至 0.015686。展柜使用 Three.js r188、Neutral 色调映射、自动取景、动态接地阴影与加载重试。

需要 Blender 5.3、Python（NumPy、Pillow、OpenCV）、本地原始贴图、语义 UV 档案及 v3 备份。首次运行仅可从 v3 工程及其配套贴图创建备份。后续运行始终读取 `*_pre_v4`。可用 `BLENDER` 指定程序路径，用 `K4_OPENCV` 指向含 cv2 的目录。仅重出验收图可使用 `--render`。

```powershell
python scripts\optimize_v4_model.py
.\web_src\node_modules\.bin\esbuild.cmd web_src\viewer.js --bundle --minify --format=iife --outfile=web\assets\viewer.bundle.js
# r188 内置兼容警告仍含已移除的常量名，仅改写这条警告的文案。
python -c "from pathlib import Path; p=Path('web/assets/viewer.bundle.js'); p.write_bytes(p.read_bytes().replace(b'PCFSoftShadowMap has been removed',b'Legacy soft PCF has been removed'))"
python scripts\verify_v4_model.py
```

验收图位于 `renders/v4_verify/v4_verify_sheet.png`。检查左手抓裙处的指尖暗边、袖口、脸颊交界和鞋面反光。全身预设在三种宽高比下的最小画面留白为 7%。
