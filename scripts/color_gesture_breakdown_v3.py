#!/usr/bin/env python3
"""
色感拆解 · 几何节奏分析 v3 (MediaPipe Pose 骨骼版)
使用 MediaPipe Pose Landmarker (Tasks API) 检测 33 个身体关键点，
基于真实骨骼关节进行几何分解。

用法：
  python color_gesture_breakdown_v3.py <图片路径> [--output result.jpg]
"""

import sys
import os
import math
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# MediaPipe Tasks API
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from mediapipe import Image as MPImage
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

# ============================================================
# 配置
# ============================================================
OUT_W, OUT_H = 1200, 1600
PANEL_RATIO = 0.30
PANEL_H = int(OUT_H * PANEL_RATIO)
IMAGE_H = OUT_H - PANEL_H
TARGET_RATIO = 3 / 4

# 模型路径
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_heavy.task"

PANEL_BG = (252, 250, 245)
TEXT_DARK = (38, 34, 28)
TEXT_MID = (72, 64, 54)
TEXT_SOFT = (130, 120, 105)

GEO_COLORS = [
    (235, 94, 40, 140),     # ① 橙红 - 头部
    (28, 126, 214, 130),    # ② 蓝 - 躯干
    (46, 174, 126, 130),    # ③ 绿 - 左上臂
    (80, 200, 150, 130),    # ④ 浅绿 - 左前臂
    (245, 185, 35, 130),    # ⑤ 金黄 - 右上臂
    (255, 210, 80, 130),    # ⑥ 浅金黄 - 右前臂
    (148, 78, 199, 130),    # ⑦ 紫 - 左大腿
    (180, 120, 220, 130),   # ⑧ 浅紫 - 左小腿
    (230, 60, 100, 130),    # ⑨ 玫红 - 右小腿(滑动腿⭐)
]

# 身体部位定义
# MediaPipe 33 点索引:
# 0-10: 面部 | 11-12: 肩 | 13-14: 肘 | 15-16: 腕 | 17-18: 小指 | 19-20: 食指 | 21-22: 拇指
# 23-24: 髋 | 25-26: 膝 | 27-28: 踝 | 29-30: 脚跟 | 31-32: 脚趾
BODY_PARTS = [
    ("head", list(range(11)), "ellipse", 0,
     "头部 = 椭圆体", "椭圆包裹头部,确定身体比例锚点"),
    ("torso", [11, 12, 23, 24], "trapezoid", 1,
     "躯干 = 核心梯形", "肩→髋的梯形结构,力量传导核心"),
    ("left_upper_arm", [11, 13], "bone_rect", 2,
     "左上臂 = 力臂矩形", "上臂骨骼的几何轴"),
    ("left_forearm", [13, 15], "bone_rect", 3,
     "左前臂 = 力臂矩形", "前臂延伸的运动矢量"),
    ("right_upper_arm", [12, 14], "bone_rect", 4,
     "右上臂 = 力臂矩形", "上臂骨骼的几何轴"),
    ("right_forearm", [14, 16], "bone_rect", 5,
     "右前臂 = 力臂矩形", "前臂延伸的运动矢量"),
    ("left_thigh", [23, 25], "bone_rect", 6,
     "左大腿 = 支撑柱", "承重腿的大腿骨架"),
    ("left_calf", [25, 27], "bone_rect", 7,
     "左小腿 = 支撑柱", "承重腿的小腿延伸"),
    ("right_thigh", [24, 26], "bone_rect", 4,
     "右大腿 = 摆动轴", "滑动腿的大腿骨架"),
    ("right_calf", [26, 28], "bone_rect", 8,
     "滑动腿 = 太空步弧 ⭐", "后滑小腿,太空步视觉错觉来源"),
]

FONT_CANDIDATES = [
    "C:/Windows/Fonts/ZCOOL_Kuaile.ttf",
    "C:/Windows/Fonts/FZZJ_XLSTJW.TTF",
    "C:/Windows/Fonts/Muyao-Softbrush.ttf",
    "C:/Windows/Fonts/simkai.ttf",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/msyh.ttc",
]


def load_font(size: int, prefer_handwrite: bool = False):
    candidates = list(FONT_CANDIDATES)
    if prefer_handwrite:
        handwrite = [f for f in candidates if any(
            kw in os.path.basename(f).lower()
            for kw in ['kuaile', 'zcool', 'fzzj', 'muyao', 'kai']
        )]
        candidates = handwrite + [f for f in candidates if f not in handwrite]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except (IOError, OSError):
                continue
    return ImageFont.load_default()


# ============================================================
# Pose Detection (new Tasks API)
# ============================================================

def detect_pose_landmarks(image_bgr: np.ndarray):
    """用 MediaPipe Tasks API 检测姿态,返回 33 个归一化 landmarks [{x,y,z,vis}]"""
    import tempfile

    if not MODEL_PATH.exists():
        print(f"❌ 模型文件不存在: {MODEL_PATH}")
        return None

    h, w = image_bgr.shape[:2]

    # MPImage 新版 API: 先存临时文件再 create_from_file
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_tmp = Image.fromarray(rgb)
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        pil_tmp.save(f, format='PNG')
        tmp_path = f.name

    try:
        mp_image = MPImage.create_from_file(tmp_path)
    finally:
        os.unlink(tmp_path)

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.pose_landmarks:
        return None

    landmarks = []
    for lm in result.pose_landmarks[0]:
        landmarks.append({
            "x": lm.x * w,
            "y": lm.y * h,
            "z": lm.z,
            "visibility": lm.visibility or 0.0,
        })
    return landmarks


# ============================================================
# 构建骨骼几何体
# ============================================================

def build_bone_zones(landmarks: list):
    zones = []
    for part in BODY_PARTS:
        name, indices, geo_type, color_idx, label, desc = part
        pts = [(landmarks[i]["x"], landmarks[i]["y"]) for i in indices]
        vis = min(landmarks[i]["visibility"] for i in indices)

        if vis < 0.4:
            continue

        zone = {
            "name": name, "geo_type": geo_type,
            "color_idx": color_idx, "label": label, "desc": desc,
        }

        if geo_type == "ellipse":
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            rx = max(int((max(xs) - min(xs)) * 0.65), 25)
            ry = max(int((max(ys) - min(ys)) * 0.65), 25)
            zone["center"] = (cx, cy)
            zone["axes"] = (rx, ry)

        elif geo_type == "trapezoid":
            zone["top_left"] = (int(pts[0][0]), int(pts[0][1]))
            zone["top_right"] = (int(pts[1][0]), int(pts[1][1]))
            zone["bottom_left"] = (int(pts[2][0]), int(pts[2][1]))
            zone["bottom_right"] = (int(pts[3][0]), int(pts[3][1]))

        elif geo_type == "bone_rect":
            p1, p2 = pts[0], pts[1]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            bone_len = max(math.hypot(dx, dy), 10)
            angle = math.degrees(math.atan2(-dy, dx))
            thickness = max(bone_len * 0.28, 16)
            zone["center"] = (int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2))
            zone["size"] = (int(bone_len), int(thickness))
            zone["angle"] = angle
            zone["joint_from"] = (int(p1[0]), int(p1[1]))
            zone["joint_to"] = (int(p2[0]), int(p2[1]))

        zones.append(zone)
    return zones


# ============================================================
# 关节角度
# ============================================================

def calc_joint_angles(landmarks: list):
    def angle_between(a, b, c):
        ba = (a[0] - b[0], a[1] - b[1])
        bc = (c[0] - b[0], c[1] - b[1])
        dot = ba[0] * bc[0] + ba[1] * bc[1]
        mag = math.hypot(*ba) * math.hypot(*bc)
        return math.degrees(math.acos(max(-1, min(1, dot / mag)))) if mag > 1e-6 else 0

    def get(idx):
        return (landmarks[idx]["x"], landmarks[idx]["y"])

    angles = {}
    try:
        if landmarks[13]["visibility"] > 0.4 and landmarks[15]["visibility"] > 0.4:
            angles["left_elbow"] = angle_between(get(11), get(13), get(15))
        if landmarks[14]["visibility"] > 0.4 and landmarks[16]["visibility"] > 0.4:
            angles["right_elbow"] = angle_between(get(12), get(14), get(16))
        if landmarks[25]["visibility"] > 0.4 and landmarks[27]["visibility"] > 0.4:
            angles["left_knee"] = angle_between(get(23), get(25), get(27))
        if landmarks[26]["visibility"] > 0.4 and landmarks[28]["visibility"] > 0.4:
            angles["right_knee"] = angle_between(get(24), get(26), get(28))
        angles["left_shoulder"] = angle_between(get(13), get(11), get(23))
        angles["right_shoulder"] = angle_between(get(14), get(12), get(24))
        ms = ((get(11)[0] + get(12)[0]) / 2, (get(11)[1] + get(12)[1]) / 2)
        mh = ((get(23)[0] + get(24)[0]) / 2, (get(23)[1] + get(24)[1]) / 2)
        angles["torso_lean"] = angle_between(ms, mh, (mh[0], mh[1] - 100))
    except (IndexError, KeyError):
        pass
    return angles


# ============================================================
# 绘制函数
# ============================================================

def draw_bone_overlay(draw: ImageDraw.ImageDraw, zones: list):
    for zone in zones:
        color = GEO_COLORS[zone["color_idx"]]
        gt = zone["geo_type"]

        if gt == "ellipse":
            cx, cy = zone["center"]
            rx, ry = zone["axes"]
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry),
                         fill=color, outline=(255, 255, 255, 200), width=3)

        elif gt == "trapezoid":
            pts = [zone["top_left"], zone["top_right"],
                   zone["bottom_right"], zone["bottom_left"]]
            draw.polygon(pts, fill=color, outline=(255, 255, 255, 200))

        elif gt == "bone_rect":
            cx, cy = zone["center"]
            fw, fh = zone["size"]
            a = math.radians(zone["angle"])
            cos_a, sin_a = math.cos(a), math.sin(a)
            hw, hh = fw / 2, fh / 2
            corners = [
                (cx + hw*cos_a - hh*sin_a, cy - hw*sin_a - hh*cos_a),
                (cx - hw*cos_a - hh*sin_a, cy + hw*sin_a - hh*cos_a),
                (cx - hw*cos_a + hh*sin_a, cy + hw*sin_a + hh*cos_a),
                (cx + hw*cos_a + hh*sin_a, cy - hw*sin_a + hh*cos_a),
            ]
            draw.polygon([(int(x), int(y)) for x, y in corners],
                         fill=color, outline=(255, 255, 255, 200))
            for pt in [zone.get("joint_from"), zone.get("joint_to")]:
                if pt:
                    draw.ellipse((pt[0] - 8, pt[1] - 8, pt[0] + 8, pt[1] + 8),
                                 fill=(255, 255, 255, 230), outline=color[:3] + (255,), width=3)


def draw_skeleton(draw: ImageDraw.ImageDraw, landmarks: list):
    connections = [
        (11, 12), (11, 23), (12, 24), (23, 24),
        (11, 13), (13, 15), (12, 14), (14, 16),
        (23, 25), (25, 27), (24, 26), (26, 28),
        (27, 29), (28, 30), (29, 31), (30, 32),
    ]
    for a, b in connections:
        if landmarks[a]["visibility"] > 0.4 and landmarks[b]["visibility"] > 0.4:
            draw.line(((int(landmarks[a]["x"]), int(landmarks[a]["y"])),
                       (int(landmarks[b]["x"]), int(landmarks[b]["y"]))),
                      fill=(255, 255, 255, 170), width=2)
    for lm in landmarks:
        if lm["visibility"] > 0.5:
            x, y = int(lm["x"]), int(lm["y"])
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 255, 255, 190))


def draw_numbered_dots(draw: ImageDraw.ImageDraw, zones: list):
    for i, zone in enumerate(zones):
        color = GEO_COLORS[zone["color_idx"]]
        gt = zone["geo_type"]
        if gt == "ellipse":
            x, y = zone["center"]
        elif gt == "trapezoid":
            x = (zone["top_left"][0] + zone["top_right"][0] +
                 zone["bottom_left"][0] + zone["bottom_right"][0]) // 4
            y = (zone["top_left"][1] + zone["top_right"][1] +
                 zone["bottom_left"][1] + zone["bottom_right"][1]) // 4
        elif gt == "bone_rect":
            x, y = zone["center"]
        else:
            continue
        r = 22
        draw.ellipse((x - r, y - r, x + r, y + r),
                     fill=color[:3] + (220,), outline=(255, 255, 255, 250), width=3)
        font = load_font(16)
        s = str(i + 1)
        bb = font.getbbox(s)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.text((x - tw // 2, y - th // 2 - 1), s, font=font, fill=(255, 255, 255))


def draw_angle_labels(draw: ImageDraw.ImageDraw, landmarks: list, angles: dict):
    font = load_font(14)
    spots = {
        "left_elbow": (13, "左肘"), "right_elbow": (14, "右肘"),
        "left_knee": (25, "左膝"), "right_knee": (26, "右膝 ⭐"),
        "left_shoulder": (11, "左肩"), "right_shoulder": (12, "右肩"),
    }
    for key, (idx, label) in spots.items():
        if key in angles and landmarks[idx]["visibility"] > 0.4:
            x, y = int(landmarks[idx]["x"]), int(landmarks[idx]["y"])
            text = f"{int(angles[key])}°"
            bb = font.getbbox(text); tw, th = bb[2] - bb[0], bb[3] - bb[1]
            draw.rounded_rectangle(
                (x - tw // 2 - 8, y + 10, x + tw // 2 + 8, y + 10 + th + 8),
                radius=8, fill=(0, 0, 0, 160),
            )
            draw.text((x - tw // 2, y + 14), text, font=font, fill=(255, 255, 255))


# ============================================================
# 底部分析面板
# ============================================================

def render_panel(draw: ImageDraw.ImageDraw, zones: list, angles: dict):
    px, py = 20, IMAGE_H + 12
    pw, ph = OUT_W - 40, PANEL_H - 24

    draw.rounded_rectangle((px, py, px + pw, py + ph), radius=28,
                           fill=(252, 250, 245, 248), outline=(200, 190, 175, 80), width=2)

    draw.text((px + 30, py + 22), "色感拆解 · 骨骼几何分析",
              font=load_font(28, True), fill=TEXT_DARK)
    draw.text((px + 420, py + 32), "MediaPipe 33点骨骼 → 几何分解 + 关节角度",
              font=load_font(14), fill=TEXT_SOFT)

    sep_y = py + 68
    draw.line((px + 30, sep_y, px + pw - 30, sep_y), fill=(200, 190, 175, 100), width=1)

    # 左半区: 图例
    top = sep_y + 14
    for i, z in enumerate(zones[:10]):
        row, col = i % 5, i // 5
        lx, ly = px + 30 + col * 380, top + row * 62
        draw.rectangle((lx, ly + 2, lx + 26, ly + 28),
                       fill=GEO_COLORS[z["color_idx"]][:3] + (220,),
                       outline=(255, 255, 255, 180))
        draw.text((lx + 36, ly), f"● {i+1}", font=load_font(16), fill=TEXT_DARK)
        draw.text((lx + 68, ly), z["label"], font=load_font(16), fill=TEXT_MID)
        draw.text((lx + 36, ly + 26), z["desc"], font=load_font(13), fill=TEXT_SOFT)

    # 右半区: 关节角度
    ax, ay = px + pw - 310, top
    draw.text((ax, ay), "📐 关节角度分析", font=load_font(18, True), fill=TEXT_DARK)

    name_cn = {"left_elbow": "左肘", "right_elbow": "右肘",
               "left_knee": "左膝", "right_knee": "右膝 ⚡",
               "left_shoulder": "左肩", "right_shoulder": "右肩",
               "torso_lean": "躯干前倾"}
    for j, (name, val) in enumerate(sorted(angles.items(), key=lambda x: x[1], reverse=True)):
        jy = ay + 36 + j * 32
        bar_color = (235, 94, 40) if val > 120 else (46, 174, 126) if val < 80 else (245, 185, 35)
        draw.rectangle((ax, jy + 6, ax + int(val * 1.5), jy + 20), fill=bar_color + (180,))
        draw.text((ax + 6, jy), f"{name_cn.get(name, name)}: {int(val)}°",
                  font=load_font(14), fill=TEXT_DARK)

    # 总结
    by = py + ph - 38
    draw.line((px + 30, by, px + pw - 30, by), fill=(200, 190, 175, 100), width=1)
    draw.text((px + 30, by + 8),
              "基于 MediaPipe 33点骨骼 → 每段肢体 = 旋转矩形 → 关节角度 = 动作张力 → 看懂结构就能画出节奏",
              font=load_font(14), fill=TEXT_SOFT)


# ============================================================
# 主渲染
# ============================================================

def render(image_path: str, output_path: str = None):
    print(f"\n🎨 色感拆解 v3 · MediaPipe 骨骼几何分析")
    print(f"   图片: {image_path}")

    # 1. 加载
    print("📐 加载图片...")
    pil_img = Image.open(image_path).convert("RGBA")
    w, h = pil_img.size
    src_ratio = w / h
    if src_ratio > TARGET_RATIO:
        nw = int(h * TARGET_RATIO)
        pil_img = pil_img.crop(((w - nw) // 2, 0, (w + nw) // 2, h))
    else:
        nh = int(w / TARGET_RATIO)
        pil_img = pil_img.crop((0, (h - nh) // 2, w, (h + nh) // 2))
    pil_img = pil_img.resize((OUT_W, IMAGE_H), Image.LANCZOS)

    img_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    # 2. Pose Detection
    print("🦴 MediaPipe Pose 检测中...")
    landmarks = detect_pose_landmarks(img_bgr)

    if landmarks is None:
        print("❌ 未检测到人体姿态")
        return None, [], {}

    vis = sum(1 for lm in landmarks if lm["visibility"] > 0.5)
    print(f"   检测到 {vis}/33 个高置信度关键点")

    # 3. 关节角度
    print("📐 计算关节角度...")
    angles = calc_joint_angles(landmarks)
    for n, v in angles.items():
        print(f"   {n}: {int(v)}°")

    # 4. 几何体
    print("🔷 构建骨骼几何体...")
    zones = build_bone_zones(landmarks)
    print(f"   {len(zones)} 个几何体")

    # 5. 渲染
    print("🎨 渲染...")
    canvas = Image.new("RGBA", (OUT_W, OUT_H), PANEL_BG + (255,))
    canvas.paste(pil_img, (0, 0))

    # 骨骼
    sk = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw_skeleton(ImageDraw.Draw(sk), landmarks)
    canvas = Image.alpha_composite(canvas, sk)

    # 几何
    go = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw_bone_overlay(ImageDraw.Draw(go), zones)
    canvas = Image.alpha_composite(canvas, go)

    # 编号
    nd = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw_numbered_dots(ImageDraw.Draw(nd), zones)
    canvas = Image.alpha_composite(canvas, nd)

    # 角度
    al = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw_angle_labels(ImageDraw.Draw(al), landmarks, angles)
    canvas = Image.alpha_composite(canvas, al)

    # 面板
    pl = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    render_panel(ImageDraw.Draw(pl), zones, angles)
    canvas = Image.alpha_composite(canvas, pl)

    # 6. 导出
    if output_path is None:
        output_path = os.path.splitext(image_path)[0] + "_骨骼拆解.jpg"
    canvas.convert("RGB").save(output_path, "JPEG", quality=95)
    print(f"\n✅ 已保存: {output_path}")
    return output_path, zones, angles


def main():
    if len(sys.argv) < 2:
        print("用法: python color_gesture_breakdown_v3.py <图片路径> [--output result.jpg]")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"❌ 找不到文件: {image_path}")
        sys.exit(1)

    output_path = None
    for i, a in enumerate(sys.argv[2:]):
        if a == "--output" and i + 2 < len(sys.argv):
            output_path = sys.argv[i + 3]
    render(image_path, output_path)


if __name__ == "__main__":
    main()
