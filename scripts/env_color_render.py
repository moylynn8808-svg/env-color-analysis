#!/usr/bin/env python3
"""
Phase 2: 环境色影响拆解标注图生成器
输入：照片路径
输出：3:4 童趣手写风标注图（JPG）

用法：
  python env_color_render.py <照片路径>
  python env_color_render.py photo.jpg --output result.jpg
  python env_color_render.py photo.jpg --font "C:/path/to/handwriting.ttf"
"""

import sys
import os
import math
import json
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("请先安装 Pillow: pip install pillow")
    sys.exit(1)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from env_color_analyze import (
    analyze, load_and_crop, hex_to_rgb,
    perceive_brightness, color_temperature, saturation,
)

# ============================================================
# 画布规格
# ============================================================
OUT_W, OUT_H = 1200, 1600
PANEL_RATIO = 0.32  # 底部面板占比
PANEL_H = int(OUT_H * PANEL_RATIO)  # 512px
IMAGE_H = OUT_H - PANEL_H  # 1088px

# ============================================================
# 配色常量
# ============================================================
PANEL_BG = (255, 253, 248)  # 暖白底 (RGB)
PANEL_BG_A = (255, 253, 248, 250)
TEXT_DARK = (45, 40, 34)       # 深灰褐
TEXT_MID = (84, 75, 65)        # 中灰褐
TEXT_SOFT = (103, 91, 75)      # 浅褐
TEXT_VERY_SOFT = (140, 130, 115)  # 更浅
SEP_LINE = (200, 190, 175)     # 分隔线
DOT_RING = (255, 255, 255)     # 圆点白边

# ============================================================
# 字体加载
# ============================================================

# 手写体候选列表（用户可以安装后指定 --font）
FONT_CANDIDATES = [
    # 用户可能安装的手写体（优先）
    "C:/Windows/Fonts/ZCOOL_Kuaile.ttf",       # 站酷快乐体
    "C:/Windows/Fonts/FZZJ_XLSTJW.TTF",         # 方正静蕾简体
    "C:/Windows/Fonts/Muyao-Softbrush.ttf",     # 沐瑶软笔手写体
    "C:/Windows/Fonts/simkai.ttf",              # 楷体（系统自带）
    "C:/Windows/Fonts/simhei.ttf",              # 黑体（最后回退）
    "C:/Windows/Fonts/msyh.ttc",                # 微软雅黑
]


def load_fonts(user_font: str = None):
    """加载字体，优先用户指定的手写体"""
    fonts = {}

    # 用户指定字体 → 最优先
    candidates = FONT_CANDIDATES[:]
    if user_font and os.path.exists(user_font):
        candidates.insert(0, user_font)

    def _load(size: int, prefer: list = None):
        paths = (prefer or []) + candidates
        for fp in paths:
            if not fp or not os.path.exists(fp):
                continue
            try:
                return ImageFont.truetype(fp, size)
            except (IOError, OSError):
                continue
        return ImageFont.load_default()

    # 标题用手写体（如果有的话）
    handwrite_paths = [user_font] if user_font else []
    for fp in candidates:
        if any(kw in os.path.basename(fp).lower() for kw in ['kuaile', 'zcool', 'fzzj', 'muyao', 'kai']):
            if os.path.exists(fp):
                handwrite_paths.append(fp)
                break

    fonts["title"] = _load(34, handwrite_paths)
    fonts["subtitle"] = _load(24)
    fonts["body"] = _load(20)
    fonts["small"] = _load(17)
    fonts["tiny"] = _load(14)
    fonts["badge_num"] = _load(18)  # 圆点编号专用
    fonts["hex"] = _load(15)  # #色号
    fonts["conclusion"] = _load(22)
    return fonts


# ============================================================
# 绘制工具
# ============================================================

def draw_rounded_rect(draw, xy, radius, fill=None, outline=None, width=1):
    """手画圆角矩形"""
    x1, y1, x2, y2 = xy
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    if fill:
        draw.rectangle((x1 + r, y1, x2 - r, y2), fill=fill)
        draw.rectangle((x1, y1 + r, x2, y2 - r), fill=fill)
        draw.pieslice((x1, y1, x1 + 2 * r, y1 + 2 * r), 180, 270, fill=fill)
        draw.pieslice((x2 - 2 * r, y1, x2, y1 + 2 * r), 270, 360, fill=fill)
        draw.pieslice((x1, y2 - 2 * r, x1 + 2 * r, y2), 90, 180, fill=fill)
        draw.pieslice((x2 - 2 * r, y2 - 2 * r, x2, y2), 0, 90, fill=fill)
    if outline:
        draw.arc((x1, y1, x1 + 2 * r, y1 + 2 * r), 180, 270, fill=outline, width=width)
        draw.arc((x2 - 2 * r, y1, x2, y1 + 2 * r), 270, 360, fill=outline, width=width)
        draw.arc((x1, y2 - 2 * r, x1 + 2 * r, y2), 90, 180, fill=outline, width=width)
        draw.arc((x2 - 2 * r, y2 - 2 * r, x2, y2), 0, 90, fill=outline, width=width)
        draw.line((x1 + r, y1, x2 - r, y1), fill=outline, width=width)
        draw.line((x1 + r, y2, x2 - r, y2), fill=outline, width=width)
        draw.line((x1, y1 + r, x1, y2 - r), fill=outline, width=width)
        draw.line((x2, y1 + r, x2, y2 - r), fill=outline, width=width)


def text_box(draw, xy, text, font, fill):
    """安全的文本绘制"""
    draw.text(xy, text, font=font, fill=fill)


# ============================================================
# 几何色块（图片区域 overlay）
# ============================================================

# 几何色块透明度配置（按色块角色）
# 对应 SKILL.md §9 的透明度建议范围
GEOMETRY_ALPHA = {
    "env_main": 55,         # 环境主色 → 25-40% 建议上限
    "lit_white": 45,        # 受光白   → 20-35% 建议上限
    "shadow": 70,           # 阴影色   → 30-50% 建议上限
    "reflection": 55,       # 反光色   → 35-60%
    "anchoring_dark": 90,   # 压重色   → 45-70% 建议上限
}


def draw_geometry_overlays(draw, w, h, palette):
    """在图片区域绘制半透明几何色块（透明度由 GEOMETRY_ALPHA 统一管理）"""
    env = [c for c in palette if c["role"] == "env_main"]
    lit = [c for c in palette if c["role"] == "lit_white"]
    shd = [c for c in palette if c["role"] == "shadow"]
    ref = [c for c in palette if c["role"] == "reflection"]
    anc = [c for c in palette if c["role"] == "anchoring_dark"]

    # 环境主色 → 顶部梯形光罩
    for i, c in enumerate(env[:2]):
        r, g, b = hex_to_rgb(c["hex"])
        y_bottom = int(h * (0.3 + i * 0.15))
        draw.polygon(
            (0, 0, w, 0, w, y_bottom + 40, 0, y_bottom),
            fill=(r, g, b, GEOMETRY_ALPHA["env_main"]),
        )

    # 受光白 → 中央大矩形
    if lit:
        c = lit[0]
        r, g, b = hex_to_rgb(c["hex"])
        draw.rectangle(
            (int(w * 0.08), int(h * 0.15), int(w * 0.92), int(h * 0.78)),
            fill=(r, g, b, GEOMETRY_ALPHA["lit_white"]),
        )

    # 阴影 → 底部暗带
    for i, c in enumerate(shd[:2]):
        r, g, b = hex_to_rgb(c["hex"])
        y0 = int(h * (0.62 + i * 0.11))
        y1 = y0 + int(h * 0.09)
        draw.polygon(
            (0, y0, w, y0 - 25, w, y1, 0, y1 + 30),
            fill=(r, g, b, GEOMETRY_ALPHA["shadow"]),
        )

    # 反光 → 中下部椭圆光斑
    for i, c in enumerate(ref[:2]):
        r, g, b = hex_to_rgb(c["hex"])
        cx, cy = w // 2, int(h * (0.58 + i * 0.13))
        rx, ry = int(w * 0.45), int(h * 0.06)
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry),
                     fill=(r, g, b, GEOMETRY_ALPHA["reflection"]))

    # 压重色 → 最底部窄带
    if anc:
        c = anc[0]
        r, g, b = hex_to_rgb(c["hex"])
        draw.rectangle((0, int(h * 0.88), w, h),
                       fill=(r, g, b, GEOMETRY_ALPHA["anchoring_dark"]))


# ============================================================
# 编号圆点
# ============================================================

def _has_overlap(x1, y1, x2, y2, min_dist=56):
    """检查两个圆点是否重叠（欧几里得距离 < min_dist）"""
    dx = x1 - x2
    dy = y1 - y2
    return (dx * dx + dy * dy) < (min_dist * min_dist)


def draw_badges(draw, w, h, palette, fonts):
    """在图片区域绘制编号圆点（带碰撞检测，避免重叠）"""
    num_font = fonts["badge_num"]

    # 避开画面中央主体的预设位置
    preset = [
        (w - 110, 70),       # ① 右上
        (w - 110, 220),      # ② 右中上
        (w // 2, 45),        # ③ 顶部中
        (180, h - 130),      # ④ 左下
        (w - 180, h - 100),  # ⑤ 右下
        (100, 200),          # ⑥ 左上
        (w // 2, h - 50),    # ⑦ 底部中
        (80, h - 50),        # ⑧ 左下内
        (w - 80, h // 2),    # ⑨ 右中
    ]

    placed = []  # 已放置圆点的 (x, y)
    radius = 24
    min_dist = radius * 2 + 10  # 两个圆点不重叠的最小间距

    for i, color in enumerate(palette[:9]):
        x, y = preset[i]

        # 碰撞检测：与已放置圆点逐一对比，重叠则偏移
        attempts = 0
        while any(_has_overlap(x, y, px, py, min_dist) for px, py in placed):
            x += 28
            y += 12
            attempts += 1
            if attempts > 12:
                break  # 防止无限循环

        # 边界 clamp，防止偏移出画布
        x = max(radius + 4, min(w - radius - 4, x))
        y = max(radius + 4, min(h - radius - 4, y))

        placed.append((x, y))

        r, g, b = hex_to_rgb(color["hex"])

        # 半透明填充圆
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=(r, g, b, 210),
            outline=DOT_RING + (245,),
            width=4,
        )

        # 编号数字
        num = str(i + 1)
        bbox = num_font.getbbox(num)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(
            (x - tw // 2, y - th // 2 - 1),
            num, font=num_font, fill=TEXT_DARK + (255,),
        )


# ============================================================
# 底部说明面板
# ============================================================

def render_panel(draw, palette, conclusion, fonts):
    """绘制整个底部面板"""
    px, py = 24, IMAGE_H + 14
    pw = OUT_W - 48
    ph = PANEL_H - 28

    # 面板背景
    draw_rounded_rect(draw, (px, py, px + pw, py + ph), radius=30, fill=PANEL_BG_A)
    draw_rounded_rect(draw, (px, py, px + pw, py + ph), radius=30,
                      outline=(200, 190, 178, 90), width=2)

    # ---- 标题行 ----
    title_y = py + 26
    draw.text((px + 32, title_y), "环境色拆解", font=fonts["title"], fill=TEXT_DARK)
    draw.text((px + 220, title_y + 10),
              "看照片里的小圆点编号 → 对照下方色卡与说明",
              font=fonts["tiny"], fill=TEXT_SOFT)

    # ---- 分隔线 ----
    div_y = title_y + 52
    draw.line((px + 32, div_y, px + pw - 32, div_y), fill=SEP_LINE + (120,), width=1)

    # ---- 左半区：色卡 ----
    cards_top = div_y + 20
    draw_color_cards_grid(draw, px + 32, cards_top, palette, fonts)

    # ---- 右半区：几何体关系 + 结论 ----
    right_x = px + pw // 2 + 8
    right_top = cards_top
    draw_geometry_section(draw, right_x, right_top, palette, fonts)
    draw_conclusion_section(draw, right_x, right_top + 60 + len(palette) * 34, conclusion, fonts)


def draw_color_cards_grid(draw, start_x, start_y, palette, fonts):
    """2列 × N行点状色卡，紧凑排列"""
    cols, rows = 2, (len(palette[:8]) + 1) // 2
    card_w, card_h = 260, 72
    gap_x, gap_y = 16, 8

    for i, color in enumerate(palette[:8]):
        row = i % rows
        col = i // rows
        cx = start_x + col * (card_w + gap_x)
        cy = start_y + row * (card_h + gap_y)

        r, g, b = hex_to_rgb(color["hex"])

        # 主圆点
        dot_x, dot_y = cx + 24, cy + 30
        dot_r = 18
        draw.ellipse(
            (dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r),
            fill=(r, g, b, 255),
            outline=DOT_RING + (230,),
            width=3,
        )

        # 卫星小点
        for angle, dist, sr in [(35, 27, 4), (155, 23, 3), (275, 25, 3.5)]:
            dx = int(math.cos(math.radians(angle)) * dist)
            dy = int(math.sin(math.radians(angle)) * dist)
            draw.ellipse(
                (dot_x + dx - sr, dot_y + dy - sr, dot_x + dx + sr, dot_y + dy + sr),
                fill=(r, g, b, 140),
            )

        # 色名
        draw.text((cx + 54, cy + 8), color["name"], font=fonts["body"], fill=TEXT_DARK)
        # 色号
        draw.text((cx + 54, cy + 36), color["hex"], font=fonts["hex"], fill=TEXT_MID)
        # 短说明（≤16字）
        short = color["description"][:18]
        draw.text((cx + 54, cy + 54), short, font=fonts["tiny"], fill=TEXT_SOFT)


def draw_geometry_section(draw, x, y, palette, fonts):
    """几何体关系区域"""
    icons = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨"]
    roles = {
        "env_main": "大面积色块",
        "lit_white": "受光面",
        "shadow": "阴影区域",
        "reflection": "环境反光",
        "anchoring_dark": "最深压重区",
    }

    draw.text((x, y), "几何体关系", font=fonts["subtitle"], fill=TEXT_DARK)

    line_y = y + 40
    for i, color in enumerate(palette[:9]):
        if i >= len(icons):
            break
        role = roles.get(color["role"], "区域")
        line = f"{icons[i]}  {color['name']}  ＝  {role}"
        draw.text((x, line_y), line, font=fonts["body"], fill=TEXT_MID)
        line_y += 34


def draw_conclusion_section(draw, x, y, conclusion, fonts):
    """结论区域（按文本宽度自动换行）"""
    font_title = fonts["subtitle"]
    font_body = fonts["small"]
    max_line_width = 280  # 右半区可用宽度

    draw.text((x, y), "结论", font=font_title, fill=TEXT_DARK)

    # 按宽度自适应换行，不再依赖硬编码的"由"字检测
    chars = list(conclusion)
    lines = []
    current = ""
    for ch in chars:
        trial = current + ch
        bbox = font_body.getbbox(trial)
        if bbox[2] - bbox[0] > max_line_width and current:
            lines.append(current)
            current = ch
        else:
            current = trial
    if current:
        lines.append(current)

    line_y = y + 38
    for line in lines[:3]:  # 最多 3 行，超出截断
        draw.text((x, line_y), line, font=font_body, fill=TEXT_MID)
        line_y += 24


# ============================================================
# 主渲染
# ============================================================

def render(image_path: str, output_path: str = None, font_path: str = None):
    """主入口"""

    print(f"\n🎨 生成环境色拆解标注图...")

    # 0. 字体
    print("🔤 加载字体...")
    fonts = load_fonts(font_path)

    # 1. 分析
    print("📊 分析环境色...")
    analysis = analyze(image_path)
    palette = analysis["palette"]
    conclusion = analysis["conclusion"]
    scene = analysis["scene_type"]
    print(f"   场景: {scene}  |  色卡: {len(palette)} 色")

    # 2. 加载原图并裁切
    print("📐 裁切 3:4...")
    img = load_and_crop(image_path)

    # 分离图片区
    img_portion = img.crop((0, 0, OUT_W, IMAGE_H)).convert("RGBA")
    canvas = Image.new("RGBA", (OUT_W, OUT_H), (255, 253, 248, 255))
    canvas.paste(img_portion, (0, 0))

    # 3. 几何色块
    print("🔷 几何色块...")
    ov1 = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw_geometry_overlays(ImageDraw.Draw(ov1), OUT_W, IMAGE_H, palette)
    canvas = Image.alpha_composite(canvas, ov1)

    # 4. 编号圆点
    print("🔵 编号圆点...")
    ov2 = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw_badges(ImageDraw.Draw(ov2), OUT_W, IMAGE_H, palette, fonts)
    canvas = Image.alpha_composite(canvas, ov2)

    # 5. 底部面板
    print("📋 说明面板...")
    ov3 = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    render_panel(ImageDraw.Draw(ov3), palette, conclusion, fonts)
    canvas = Image.alpha_composite(canvas, ov3)

    # 6. 导出
    if output_path is None:
        # 默认输出到 D:\Evelyn's Wiki\schema\
        default_dir = Path("D:/Evelyn's Wiki/schema")
        default_dir.mkdir(parents=True, exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]
        output_path = str(default_dir / f"{base}_环境色拆解.jpg")

    final = canvas.convert("RGB")
    final.save(output_path, "JPEG", quality=95)
    print(f"\n✅ 已保存: {output_path}")
    return output_path


# ============================================================
# CLI
# ============================================================

def main():
    if len(sys.argv) < 2:
        print("用法: python env_color_render.py <照片路径> [--output result.jpg] [--font font.ttf]")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"❌ 找不到文件: {image_path}")
        sys.exit(1)

    output_path = None
    font_path = None
    args = sys.argv[2:]
    i = 0
    while i < len(args):
        if args[i] == "--output" and i + 1 < len(args):
            output_path = args[i + 1]
            i += 2
        elif args[i] == "--font" and i + 1 < len(args):
            font_path = args[i + 1]
            i += 2
        else:
            i += 1

    render(image_path, output_path, font_path)


if __name__ == "__main__":
    main()
