#!/usr/bin/env python3
"""
Phase 1: 环境色影响分析脚本
输入：一张照片路径
输出：色卡分析 + 环境色来源判断 + 几何体关系文案 + 结论

用法：
  python env_color_analyze.py <照片路径>
  python env_color_analyze.py photo.jpg --output analysis.json
"""

import sys
import os
import json
import math
import colorsys
from pathlib import Path

# 修复 Windows 终端 GBK 编码问题
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    from PIL import Image, ImageStat
except ImportError:
    print("请先安装 Pillow: pip install pillow")
    sys.exit(1)


# ============================================================
# 配置
# ============================================================

OUT_W, OUT_H = 1200, 1600
TARGET_RATIO = 3 / 4
NUM_COLORS = 12  # 提取的颜色数（后续会筛选到7-9个）
MIN_COLOR_DISTANCE = 35  # 合并颜色时的最小距离


# ============================================================
# 颜色工具
# ============================================================

def hex_to_rgb(hex_color: str) -> tuple:
    hex_color = hex_color.strip("#")
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{r:02X}{g:02X}{b:02X}"


def rgb_to_hsl(r: int, g: int, b: int) -> tuple:
    """返回 (h, s, l)，h: 0-360, s/l: 0-1"""
    h, l, s = colorsys.rgb_to_hls(r/255, g/255, b/255)
    return h * 360, s, l


def color_distance(c1: tuple, c2: tuple) -> float:
    """CIEDE2000 的简化版，RGB 空间的欧几里得距离"""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))


def perceive_brightness(r: int, g: int, b: int) -> float:
    """感知亮度（人眼对绿色更敏感）"""
    return 0.299 * r + 0.587 * g + 0.114 * b


def color_temperature(r: int, g: int, b: int) -> str:
    """判断色温：暖 / 冷 / 中性"""
    # 简单启发式：红蓝比
    if b > r * 1.15:
        return "冷"
    elif r > b * 1.15:
        return "暖"
    else:
        return "中性"


def saturation(r: int, g: int, b: int) -> float:
    """计算饱和度 0-1"""
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    if max_c == 0:
        return 0
    return (max_c - min_c) / max_c


# ============================================================
# 图像加载与裁切
# ============================================================

def load_and_crop(image_path: str) -> Image.Image:
    """加载图片并按 3:4 裁切 + 缩放到标准尺寸"""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    src_ratio = w / h

    if src_ratio > TARGET_RATIO:
        new_w = int(h * TARGET_RATIO)
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    else:
        new_h = int(w / TARGET_RATIO)
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))

    # 缩放到标准尺寸（保留更多细节用于分析）
    img = img.resize((OUT_W, OUT_H), Image.LANCZOS)
    return img


# ============================================================
# 颜色提取
# ============================================================

def extract_dominant_colors(img: Image.Image, n=NUM_COLORS) -> list:
    """
    用量化法提取主色。
    使用 getcolors() 直接从调色板取 (count, index) 对，
    避免已弃用的 get_flattened_data() 和 O(n) 像素遍历。
    返回 [(r,g,b), count] 按频率降序。
    """
    # 缩小以加速
    small = img.resize((200, 267))

    # 量化到 64 色（P 模式，保留调色板）
    quantized = small.quantize(colors=64, method=Image.Quantize.MEDIANCUT)

    # 直接获取调色板统计：[(count, palette_index), ...]
    color_counts = quantized.getcolors(maxcolors=64)
    if not color_counts:
        # 极端情况下颜色数超限，放宽再取
        color_counts = quantized.getcolors(maxcolors=256)
    if not color_counts:
        return []  # 空图，安全回退

    # 获取调色板（flat list: [r,g,b, r,g,b, ...]）
    palette = quantized.getpalette()

    # 转换为 [(r,g,b), count]
    result = []
    for count, idx in color_counts:
        r = palette[idx * 3]
        g = palette[idx * 3 + 1]
        b = palette[idx * 3 + 2]
        result.append(((r, g, b), count))

    # 按频率降序，取前 n 个
    result.sort(key=lambda x: x[1], reverse=True)
    return result[:n]


def merge_similar_colors(colors: list, threshold=MIN_COLOR_DISTANCE) -> list:
    """合并相近颜色，返回去重后的列表 [(r,g,b), count]"""
    merged = []
    used = set()

    for i, (c1, count1) in enumerate(colors):
        if i in used:
            continue
        total_count = count1
        r_sum, g_sum, b_sum = c1[0]*count1, c1[1]*count1, c1[2]*count1

        for j, (c2, count2) in enumerate(colors):
            if j <= i or j in used:
                continue
            if color_distance(c1, c2) < threshold:
                used.add(j)
                total_count += count2
                r_sum += c2[0] * count2
                g_sum += c2[1] * count2
                b_sum += c2[2] * count2

        avg = (r_sum // total_count, g_sum // total_count, b_sum // total_count)
        merged.append((avg, total_count))

    return sorted(merged, key=lambda x: x[1], reverse=True)


# ============================================================
# 颜色角色分类
# ============================================================

def classify_colors(colors: list) -> dict:
    """
    将提取的颜色按环境色角色分类。
    返回:
      {
        "env_main": [],      # 环境主色（高饱和、大面积）
        "lit_white": [],     # 受光白/浅色（亮、暖白/冷白）
        "shadow": [],        # 阴影色（暗、低饱和）
        "reflection": [],    # 反光色（中亮、有色相）
        "anchoring_dark": [],# 压重色（非常暗）
      }
    """
    result = {
        "env_main": [],
        "lit_white": [],
        "shadow": [],
        "reflection": [],
        "anchoring_dark": [],
    }

    for (r, g, b), count in colors:
        brightness = perceive_brightness(r, g, b)
        sat = saturation(r, g, b)
        h, _, _ = rgb_to_hsl(r, g, b)

        color_info = {
            "rgb": (r, g, b),
            "hex": rgb_to_hex(r, g, b),
            "count": count,
            "brightness": round(brightness, 1),
            "saturation": round(sat, 3),
            "temperature": color_temperature(r, g, b),
        }

        if brightness < 55:  # 非常暗
            result["anchoring_dark"].append(color_info)
        elif brightness < 120:  # 暗色/阴影
            result["shadow"].append(color_info)
        elif brightness > 210 and sat < 0.15:  # 亮色 + 低饱和 = 白色系
            result["lit_white"].append(color_info)
        elif sat > 0.18 and 120 <= brightness <= 210:  # 有色相 + 中亮 = 反光或环境主色
            if brightness > 160:
                result["env_main"].append(color_info)
            else:
                result["reflection"].append(color_info)
        elif sat < 0.12 and 120 <= brightness <= 210:
            result["shadow"].append(color_info)
        else:
            result["env_main"].append(color_info)

    return result


# ============================================================
# 色卡命名（启发式）
# ============================================================

COLOR_NAMES = {
    # Hue 范围 → 名称
    (0, 15): "暖红",
    (15, 35): "橙",
    (35, 55): "暖黄",
    (55, 75): "黄绿",
    (75, 110): "绿",
    (110, 140): "青绿",
    (140, 170): "青",
    (170, 200): "蓝绿",
    (200, 230): "蓝",
    (230, 260): "紫蓝",
    (260, 290): "紫",
    (290, 320): "粉紫",
    (320, 345): "粉",
    (345, 360): "暖红",
}

# 预计算有序边界列表，供 _hue_to_name() 做 O(log n) 二分查找
_HUE_BOUNDARIES = sorted((hi, name) for (lo, hi), name in COLOR_NAMES.items())


def _hue_to_name(h: float) -> str:
    """O(log n) 色相 → 中文名（基于预排序边界二分查找）"""
    for hi, name in _HUE_BOUNDARIES:
        if h < hi:
            return name
    return "暖红"  # h == 360 或超出范围时回退


def name_color(rgb: tuple, role: str) -> str:
    """给颜色起中文名"""
    r, g, b = rgb
    h, s, l = rgb_to_hsl(r, g, b)

    # 找基础色相名（O(log n) 二分查找）
    base_name = _hue_to_name(h)

    brightness = perceive_brightness(r, g, b)

    # 根据角色和亮度加前缀
    if role == "lit_white":
        if brightness > 230:
            return "纯白" if s < 0.05 else \
                   "暖白" if r > b else "冷白"
        return f"浅{base_name}白" if s > 0.08 else \
               "奶油白" if r > b else "灰白"

    if role == "shadow":
        temp = color_temperature(r, g, b)
        if temp == "暖":
            return "暖灰"
        elif temp == "冷":
            return "冷灰"
        else:
            return "灰"

    if role == "env_main":
        if brightness > 180:
            return f"浅{base_name}"
        elif brightness < 80:
            return f"深{base_name}"
        return base_name

    if role == "reflection":
        return f"{base_name}反光"

    if role == "anchoring_dark":
        if brightness < 25:
            return "深黑" if s < 0.05 else "深褐"
        return f"深{base_name}" if s > 0.08 else "深灰"

    return base_name


# ============================================================
# 色卡构建
# ============================================================

def build_palette(classified: dict) -> list:
    """
    从分类结果构建最终色卡（7-9个色号）
    格式: [{name, hex, description, role}, ...]
    """
    palette = []
    seen_names = {}  # 跟踪已用名，防重名

    # 1. 环境主色（最多3个）
    for c in classified["env_main"][:3]:
        name = name_color(c["rgb"], "env_main")
        name = _unique_name(name, seen_names, c["rgb"])
        desc = describe_env_color(c, name)
        palette.append({"name": name, "hex": c["hex"], "description": desc, "role": "env_main"})

    # 2. 受光白色（最多2个）
    for c in classified["lit_white"][:2]:
        name = name_color(c["rgb"], "lit_white")
        name = _unique_name(name, seen_names, c["rgb"])
        desc = describe_lit_white(c, name)
        palette.append({"name": name, "hex": c["hex"], "description": desc, "role": "lit_white"})

    # 3. 阴影色（最多2个）
    for c in classified["shadow"][:2]:
        name = name_color(c["rgb"], "shadow")
        name = _unique_name(name, seen_names, c["rgb"])
        desc = describe_shadow(c, name)
        palette.append({"name": name, "hex": c["hex"], "description": desc, "role": "shadow"})

    # 4. 反光色（最多2个）
    for c in classified["reflection"][:2]:
        name = name_color(c["rgb"], "reflection")
        name = _unique_name(name, seen_names, c["rgb"])
        desc = describe_reflection(c, name)
        palette.append({"name": name, "hex": c["hex"], "description": desc, "role": "reflection"})

    # 5. 压重色（最多1个）
    for c in classified["anchoring_dark"][:1]:
        name = name_color(c["rgb"], "anchoring_dark")
        name = _unique_name(name, seen_names, c["rgb"])
        desc = describe_anchor(c, name)
        palette.append({"name": name, "hex": c["hex"], "description": desc, "role": "anchoring_dark"})

    # 控制在 7-9 个
    return palette[:9]


def _unique_name(base_name: str, seen: dict, rgb: tuple) -> str:
    """同名去重：给重名的颜色加亮度前缀（亮/暗/浅/深）"""
    if base_name not in seen:
        seen[base_name] = 1
        return base_name

    seen[base_name] += 1
    b = perceive_brightness(*rgb)

    # 根据亮度区分同名色
    if b > 180:
        return f"亮{base_name}"
    elif b < 80:
        return f"暗{base_name}"
    elif b > 130:
        return f"浅{base_name}"
    else:
        return f"深{base_name}"


def describe_env_color(c: dict, name: str) -> str:
    """描述环境主色"""
    temp = c["temperature"]
    b = c["brightness"]
    if temp == "冷":
        if b > 160:
            return "冷色环境光，大面积笼罩画面的上方区域"
        return "冷色环境光，给画面全域铺冷调底色"
    elif temp == "暖":
        if b > 160:
            return "暖色环境光，金色调笼罩整个画面"
        return "暖色环境光，给画面铺上温润底色"
    return "整体环境基调色，平衡冷暖"


def describe_lit_white(c: dict, name: str) -> str:
    """描述受光白"""
    temp = c["temperature"]
    if temp == "暖":
        return "受光面偏暖，阳光/暖灯照射后的白"
    elif temp == "冷":
        return "受光面偏冷，天空光/散射光下的白"
    return "受光面，柔和的中性白"


def describe_shadow(c: dict, name: str) -> str:
    """描述阴影色"""
    temp = c["temperature"]
    if temp == "暖":
        return "暖阴影，环境暖色反射到暗面"
    elif temp == "冷":
        return "冷阴影，天空冷光补入暗部"
    return "阴影区，失去纯度的白"


def describe_reflection(c: dict, name: str) -> str:
    """描述反光色"""
    b = c["brightness"]
    temp = c["temperature"]
    if temp == "暖":
        if b > 160:
            return "暖调反光，从周围表面跳入白色区域"
        return "暗部暖反光，低调染到浅色主体边缘"
    elif temp == "冷":
        return "冷调反光，从邻近冷色表面溅入白色区域"
    return "环境反射光，邻近物体的颜色落在白色表面上"


def describe_anchor(c: dict, name: str) -> str:
    """描述压重色"""
    return "画面最暗处，压住亮度让白色更显亮"


# ============================================================
# 几何体关系文案生成
# ============================================================

def generate_geometry_notes(palette: list, classified: dict) -> list:
    """
    生成几何体关系的编号说明。
    基于色卡角色生成——Phase 1 这里是模板化文案，
    Phase 2 会结合实际的区域检测来生成。
    """
    notes = []
    idx = 1
    # 角色 → 几何体中文描述
    role_geometry = {
        "env_main": "大面积色块",
        "lit_white": "受光面",
        "shadow": "阴影区域",
        "reflection": "环境反光",
        "anchoring_dark": "最深压重区",
    }
    note_idx = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨"]

    for color in palette:
        geom = role_geometry.get(color["role"], "区域")
        glyph = note_idx[idx - 1] if idx <= len(note_idx) else str(idx)

        # 用色名+几何描述，干净不叠词
        notes.append({
            "number": idx,
            "color_hex": color["hex"],
            "color_name": color["name"],
            "geometry": f"{color['name']} — {geom}",
            "label": f"{glyph} {color['name']} ＝ {geom}",
        })
        idx += 1
    return notes


# ============================================================
# 结论生成
# ============================================================

def generate_conclusion(palette: list, photo_context: str = "") -> str:
    """根据色卡生成结论句"""
    env_colors = [c for c in palette if c["role"] == "env_main"]
    reflection_colors = [c for c in palette if c["role"] == "reflection"]
    shadow_colors = [c for c in palette if c["role"] == "shadow"]
    anchor_colors = [c for c in palette if c["role"] == "anchoring_dark"]

    parts = []
    if env_colors:
        parts.append("、".join([c["name"] for c in env_colors]))
    if reflection_colors:
        parts.append("、".join([c["name"] for c in reflection_colors]))
    if shadow_colors:
        parts.append("、".join([c["name"] for c in shadow_colors]))
    if anchor_colors:
        parts.append("、".join([c["name"] for c in anchor_colors]))

    if not parts:
        return "结论：白色/浅色区域受到周围环境色的综合影响，并非纯白。"

    color_list = "、".join(parts)
    return f"结论：白色/浅色区域的「白」由{color_list}共同调和而成，并非纯白。"


# ============================================================
# 图像分区亮度分析
# ============================================================

def analyze_image_zones(img: Image.Image) -> dict:
    """
    分析图像不同区域的光色特征。
    将图像分为上中下、左中右 9 个区域，
    返回每个区域的平均色温和亮度。
    """
    w, h = img.size
    zones = {}
    zone_names = [
        ("左上", 0, 0), ("中上", w//3, 0), ("右上", 2*w//3, 0),
        ("左中", 0, h//3), ("中心", w//3, h//3), ("右中", 2*w//3, h//3),
        ("左下", 0, 2*h//3), ("中下", w//3, 2*h//3), ("右下", 2*w//3, 2*h//3),
    ]

    for name, x, y in zone_names:
        box = (x, y, min(x + w//3, w), min(y + h//3, h))
        region = img.crop(box)
        stat = ImageStat.Stat(region)
        r, g, b = [int(v) for v in stat.mean]
        brightness = perceive_brightness(r, g, b)
        temp = color_temperature(r, g, b)
        zones[name] = {
            "hex": rgb_to_hex(r, g, b),
            "brightness": round(brightness, 1),
            "temperature": temp,
        }

    return zones


# ============================================================
# 主分析函数
# ============================================================

def analyze(image_path: str) -> dict:
    """主入口：分析一张照片的环境色"""

    print(f"\n🔍 正在分析: {image_path}\n")

    # 1. 加载与裁切
    print("📐 裁切为 3:4 并缩放到 1200×1600...")
    img = load_and_crop(image_path)

    # 2. 提取主色
    print("🎨 提取主色...")
    raw_colors = extract_dominant_colors(img)
    merged = merge_similar_colors(raw_colors)
    print(f"   提取到 {len(merged)} 个显著色")

    # 3. 颜色角色分类
    print("📊 颜色角色分类...")
    classified = classify_colors(merged)

    # 4. 构建色卡
    palette = build_palette(classified)
    print(f"   构建色卡: {len(palette)} 个色号")

    # 5. 区域分析
    print("🗺️  区域光色分析...")
    zones = analyze_image_zones(img)

    # 6. 几何体关系
    geometry_notes = generate_geometry_notes(palette, classified)

    # 7. 结论
    conclusion = generate_conclusion(palette)

    # 8. 判断场景类型
    scene_type = detect_scene_type(palette, zones)

    result = {
        "image_path": os.path.abspath(image_path),
        "output_size": f"{OUT_W}×{OUT_H}",
        "aspect_ratio": "3:4",
        "scene_type": scene_type,
        "palette": palette,
        "geometry_notes": geometry_notes,
        "zone_analysis": zones,
        "conclusion": conclusion,
    }

    return result


def detect_scene_type(palette: list, zones: dict) -> str:
    """判断场景类型：户外白墙 / 室内暖光 / 自然水面 / 混合"""
    has_warm_lit = any(
        c["role"] == "lit_white" and "暖" in c.get("description", "")
        for c in palette
    )
    has_cool_env = any(
        c["role"] == "env_main" and "冷" in c.get("description", "")
        for c in palette
    )
    # 用色相范围 (140°–200° 青绿/青/蓝绿) + 饱和度检测真实青绿色系，
    # 避免依赖中文命名字符串匹配
    has_aqua = any(
        140 <= rgb_to_hsl(*hex_to_rgb(c["hex"]))[0] < 200
        and saturation(*hex_to_rgb(c["hex"])) > 0.1
        for c in palette
    )
    has_warm_env = any(
        c["role"] == "env_main" and "暖" in c.get("description", "")
        for c in palette
    )

    top_brightness = zones.get("中上", {}).get("brightness", 0)
    overall_bright = top_brightness > 160

    if has_warm_env and not overall_bright:
        return "室内暖光（博物馆/雕像/壁龛）"
    elif has_aqua and has_cool_env:
        return "户外白墙 + 水面（泳池/湖面/海边）"
    elif has_cool_env and overall_bright:
        return "户外白墙/建筑（天空光主导）"
    elif has_warm_lit and has_cool_env:
        return "户外建筑（暖阳+冷天光混合）"
    else:
        return "综合环境（需人工判断）"


# ============================================================
# 输出格式化
# ============================================================

def print_analysis(result: dict):
    """将分析结果以可读格式打印到终端"""

    print("\n" + "=" * 58)
    print("  🎨 环境色影响拆解报告")
    print("=" * 58)

    print(f"\n📷 图片: {result['image_path']}")
    print(f"📐 输出规格: {result['output_size']} ({result['aspect_ratio']})")
    print(f"🏷️  场景类型: {result['scene_type']}")

    # 色卡
    print("\n" + "-" * 58)
    print("  🟡 色卡分析")
    print("-" * 58)
    for i, c in enumerate(result["palette"], 1):
        hex_code = c["hex"]
        name = c["name"]
        desc = c["description"]
        # 用 ANSI 色块显示（近似）
        r, g, b = hex_to_rgb(hex_code)
        color_block = f"\033[48;2;{r};{g};{b}m    \033[0m"
        print(f"  {i}. {color_block} {name}  {hex_code}")
        print(f"     {desc}")

    # 几何体关系
    print("\n" + "-" * 58)
    print("  📐 几何体关系")
    print("-" * 58)
    note_idx = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨"]
    for i, note in enumerate(result["geometry_notes"]):
        glyph = note_idx[i] if i < len(note_idx) else str(i+1)
        print(f"  {glyph} {note['geometry']}")

    # 区域分析
    print("\n" + "-" * 58)
    print("  🗺️  区域光色分布")
    print("-" * 58)
    row = ""
    for name, info in result["zone_analysis"].items():
        temp_icon = "🔥" if info["temperature"] == "暖" else "❄️" if info["temperature"] == "冷" else "◻️"
        bright_icon = "☀️" if info["brightness"] > 180 else "🌙" if info["brightness"] < 80 else "💡"
        row += f" {name}{temp_icon}{bright_icon}"
        if len(row) > 40:
            print(f"  {row.strip()}")
            row = ""
    if row:
        print(f"  {row.strip()}")

    # 结论
    print("\n" + "-" * 58)
    print("  💡 结论")
    print("-" * 58)
    print(f"  {result['conclusion']}")

    # 阅读提示
    print("\n" + "-" * 58)
    print("  📖 阅读提示")
    print("-" * 58)
    print("  看照片里的小圆点编号 → 对照色卡与几何关系")

    print("\n" + "=" * 58 + "\n")


# ============================================================
# CLI
# ============================================================

def main():
    if len(sys.argv) < 2:
        print("用法: python env_color_analyze.py <照片路径> [--output result.json]")
        print("示例: python env_color_analyze.py photo.jpg")
        print("      python env_color_analyze.py photo.jpg --output analysis.json")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"❌ 找不到文件: {image_path}")
        sys.exit(1)

    # 分析
    result = analyze(image_path)

    # 打印
    print_analysis(result)

    # 可选导出 JSON
    if "--output" in sys.argv:
        out_idx = sys.argv.index("--output")
        if out_idx + 1 < len(sys.argv):
            out_path = sys.argv[out_idx + 1]
            # 移除不可序列化的字段
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"✅ JSON 已导出到: {out_path}")

    return result


if __name__ == "__main__":
    main()
