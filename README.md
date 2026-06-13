# 环境色影响拆解 · 童趣手写标注图生成器

> "白色不是纯白，而是被周围环境染色后的结果。"

将照片拆解为环境色可视化分析图。适合色彩教学、绘画笔记、小红书内容创作。

---

## 效果

输入一张照片 → 输出 3:4 标注图：

- 🔷 半透明几何色块（环境光 / 阴影 / 反光 / 压重色）
- 🔵 编号圆点标注关键区域
- 🎨 圆形点状色卡（色名 + Hex + 一句话说明）
- 📐 几何体关系说明
- 💡 自动生成结论
- 🖊️ 手写感中文标注

## 安装

```bash
pip install -r requirements.txt
```

## 用法

### Phase 1：终端分析（不生成图）

```bash
python scripts/env_color_analyze.py photo.jpg
python scripts/env_color_analyze.py photo.jpg --output result.json
```

### Phase 2：生成完整标注图

```bash
python scripts/env_color_render.py photo.jpg
python scripts/env_color_render.py photo.jpg --output result.jpg
python scripts/env_color_render.py photo.jpg --font "C:/Windows/Fonts/ZCOOL_Kuaile.ttf"
```

## 推荐字体

| 字体 | 风格 |
|------|------|
| 站酷快乐体 | 圆润童趣（首选） |
| 沐瑶软笔手写体 | 温柔手写 |
| 方正静蕾简体 | 文艺手写 |
| 楷体 (simkai) | 系统自带，无需安装 |

## 适用场景

- 白墙、白色建筑、石膏像
- 室内暖光博物馆/雕像
- 泳池、水面反光
- 摄影与绘画色彩教学

## 目录

```
env-color-analysis/
├── README.md
├── SKILL.md                  # 完整 Skill 定义文档
├── requirements.txt
└── scripts/
    ├── env_color_analyze.py   # Phase 1：颜色分析
    └── env_color_render.py    # Phase 2：标注图生成
```
