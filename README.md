# 黑猫 · 五更琉璃 3D 手办精修模型与交互展柜

基于五视图参考图通过 **Tripo3D H3.1** 生成高精度初模，并在 **Blender 5.3.0** 中完成曲面光顺、3D 玫瑰花与哥特风手办底座建模、4K/2K 分区贴图重绘与全身 10 区域去溢色（De-bleed）精修的 3D 手办资产与 Three.js 交互展柜。

> 🌐 **在线 3D 交互展柜 (GitHub Pages)**：
> https://litgalire123-blip.github.io/kuroneko-3d-figurine/

## 资产规格

| 项目 | 详情 |
| --- | --- |
| 最终导出模型 | `web/assets/kuroneko_refined.glb`（16.03 MB，glTF 2.0 二进制） |
| Blender 精修工程 | `blender/kuroneko_refined.blend`（16.89 MB，已打包 4K/2K 贴图与 2K Cycles AO） |
| 网格面数 | 213,727 Triangles · 145,386 Vertices（主网格无缝焊接 + 玫瑰底层凸起压平 + 底座 35° 锐边分组） |
| 材质结构 | 双主 PBR 材质：`Mat_Face`（2,573 面 2K 移印级五官 + 2K Cycles AO）+ `Mat_Body_4K`（4K 参考图色盘校正/去溢色漫反射 + 2K Cycles AO/ORM + 2K 无损法线） |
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
│       ├── kuroneko_refined.glb    # 最终精修 3D 手办模型（16.03 MB）
│       ├── viewer.bundle.js        # Three.js 展柜打包脚本
│       └── refs/                   # 五视图原图参考
├── web_src/                        # Three.js 前端源码与 esbuild 打包配置
├── blender/
│   └── kuroneko_refined.blend      # Blender 5.3.0 精修工程（含打包贴图）
├── scripts/                        # 3D 生成、4K 贴图精修、全身去溢色与校验脚本
└── refs/                           # 原始五视图参考图
```

## 本地预览

由于浏览器 `file://` 安全限制，直接通过本地 HTTP 服务即可打开预览：

```bash
python -m http.server 8765 --directory web
# 浏览器打开 http://localhost:8765/
```
