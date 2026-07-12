# 色感拆解 · program.md

> **Loop Engineering 范式**: Claude 自主循环开发计划
> 最后更新: 2026-06-20

---

## 项目定位

将任意照片拆解为**环境色 + 物体色**双维度教学标注图。输出 3:4 童趣手写风格。
目标用户：色彩学习者、绘画教学者、小红书内容创作者。

---

## 当前状态审计 (2026-06-20)

### 已有资产
| 文件 | 功能 | 状态 |
|------|------|------|
| `env_color_analyze.py` | Phase 1: PIL 颜色提取 + 分析 JSON | ✅ 可运行 |
| `env_color_render.py` | Phase 2: PIL 渲染标注图 | ✅ 可运行 |
| `color_gesture_breakdown.py` | 几何姿态拆解 v2 (OpenCV 轮廓) | ⚠️ 被 v3 替代 |
| `color_gesture_breakdown_v3.py` | 几何姿态拆解 v3 (MediaPipe 33 点骨骼) | ✅ 主版本 |

### 已知问题
1. **双 pipeline 未统一**: 颜色分析 (env_color_*) 和姿态拆解 (color_gesture_*) 是两个独立入口，没有统一调度
2. **README 过时**: 只列了两个脚本，没提 breakdown 系列
3. **SKILL.md 过时**: 没包含姿态拆解能力
4. **无 Web 界面**: 纯 CLI，小白用户门槛高
5. **无批量处理**: 一次只能处理一张图
6. **字体依赖硬编码**: 换机器需要手动改路径

---

## 开发阶段

### Phase 1: 统一 CLI 入口 `[当前]`

**目标**: 一个命令跑完所有分析

```
python scripts/run.py photo.jpg --mode full
python scripts/run.py photo.jpg --mode color-only   # 仅颜色
python scripts/run.py photo.jpg --mode gesture-only # 仅姿态
python scripts/run.py photo.jpg --mode all --batch  # 批量
```

**具体任务**:
- [ ] 创建 `scripts/run.py` 统一调度器
- [ ] 重构 env_color_analyze 为可 import 模块
- [ ] 重构 color_gesture_breakdown_v3 为可 import 模块
- [ ] 统一配置: 一处改 OUT_W / OUT_H / 色板 / 字体
- [ ] 删除旧版 breakdown.py（归档到 archive/）

**退出条件**: `python run.py photo.jpg --mode full` 一次生成颜色标注图 + 姿态拆解图

---

### Phase 2: 输出品质提升

**目标**: 手写感更强、配色更统一、标注更清晰

- [ ] 字体自动探测: 扫描系统字体 → 自动选最优手写体
- [ ] 色板主题化: 预设 3 套（童趣明亮 / 文艺温柔 / 教学严谨）
- [ ] 标注智能避让: 色块和文字不重叠
- [ ] 增加"一句话总结"AI 生成（调用 Claude）

**退出条件**: 10 张测试图输出品质一致可发布

---

### Phase 3: Web 界面

**目标**: 浏览器拖拽上传 → 预览 → 下载

- [ ] 单页 HTML: 拖拽区域 + 参数选择 + 预览 + 下载
- [ ] Flask/FastAPI 后端包装 Python 脚本
- [ ] Vercel 部署就绪

**退出条件**: `vercel deploy` 后可公开使用

---

### Phase 4: Skill 能力扩展

**目标**: Claude Code 内直接调用

- [ ] 更新 SKILL.md 包含所有能力
- [ ] 添加 `/env-color` 快捷指令
- [ ] 支持 URL 输入（自动下载图片再分析）

---

## Loop 节奏

| 阶段 | 推荐 Loops | 每轮时间 | 判断标准 |
|------|-----------|---------|---------|
| Phase 1 | 2-3 轮 | 30min | 所有 checkbox 打勾 |
| Phase 2 | 3-5 轮 | 20min | 10 张测试图通过 |
| Phase 3 | 2-3 轮 | 45min | Vercel 返回 200 |
| Phase 4 | 1 轮 | 15min | Skill 注册成功 |

**自检**: 每轮结束后运行 `python scripts/run.py samples/test01.jpg --mode full`，确认不出错再进下一轮。

---

## 目录结构（目标）

```
env-color-analysis/
├── program.md                  # 本文件
├── SKILL.md                    # Skill 定义（与 program.md 保持同步）
├── README.md                   # 用户文档
├── requirements.txt
├── samples/                    # 测试图片集
│   ├── test01.jpg
│   └── ...
├── output/                     # 输出样例
├── scripts/
│   ├── run.py                  # 统一入口
│   ├── analyze_color.py        # 颜色分析模块（重构自 env_color_analyze）
│   ├── analyze_gesture.py      # 姿态拆解模块（重构自 breakdown_v3）
│   ├── render_annotation.py    # 标注图渲染（重构自 env_color_render）
│   └── utils.py                # 共享工具
├── web/                        # Phase 3 产物
│   ├── index.html
│   └── server.py
├── archive/                    # 旧版本归档
│   └── color_gesture_breakdown.py
└── models/
    └── pose_landmarker_heavy.task
```

---

## 决策边界

- **不要**加 AI 自动生成标注文字（Phase 1-2 阶段不引入 LLM 依赖）
- **不要**支持视频输入（保持单帧图片定位）
- **要**保持 3:4 输出比例作为唯一 default
- **要**所有中文标注使用同一字体体系
