#!/usr/bin/env python3
"""
色感拆解 · 几何节奏分析
输入：一张动态人物照片/剪影
输出：几何分解标注图 —— 把肢体拆成三角形、圆弧、椭圆等几何积木，
      叠加彩色半透明色块 + 辅助线 + 分析面板。

用法：
  python color_gesture_breakdown.py <图片路径>
  python color_gesture_breakdown.py mj_moonwalk.jpg --output result.jpg
"""

import sys
import os
import math
import json
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# 画布规格
# ============================================================
OUT_W, OUT_H = 1200, 1600
PANEL_RATIO = 0.30
PANEL_H = int(OUT_H * PANEL_RATIO)  # 480px
IMAGE_H = OUT_H - PANEL_H           # 1120px
TARGET_RATIO = 3 / 4

# ============================================================
# 配色
# ============================================================
PANEL_BG = (252, 250, 245)
TEXT_DARK = (38, 34, 28)
TEXT_MID = (72, 64, 54)
TEXT_SOFT = (130, 120, 105)
ACCENT_WARM = (235, 94, 40)     # 橙红 - 三角形
ACCENT_COOL = (28, 126, 214)    # 蓝 - 圆弧
ACCENT_GREEN = (46, 174, 126)   # 绿 - 椭圆
ACCENT_YELLOW = (245, 185, 35)  # 金黄 - 直线
ACCENT_PURPLE = (148, 78, 199)  # 紫 - 重心线

# 几何体配色
GEO_COLORS = [
    (235, 94, 40, 130),     # ① 橙红
    (28, 126, 214, 130),    # ② 蓝
    (46, 174, 126, 130),    # ③ 绿
    (245, 185, 35, 130),    # ④ 金黄
    (148, 78, 199, 130),    # ⑤ 紫
    (230, 60, 100, 130),    # ⑥ 玫红
    (20, 160, 200, 130),    # ⑦ 青
    (255, 140, 50, 130),    # ⑧ 橘
    (100, 180, 80, 130),    # ⑨ 草绿
]

# ============================================================
# 字体加载
# ============================================================

FONT_CANDIDATES = [
    "C:/Windows/Fonts/ZCOOL_Kuaile.ttf",       # 站酷快乐体
    "C:/Windows/Fonts/FZZJ_XLSTJW.TTF",         # 方正静蕾简体
    "C:/Windows/Fonts/Muyao-Softbrush.ttf",     # 沐瑶软笔手写体
    "C:/Windows/Fonts/simkai.ttf",              # 楷体
    "C:/Windows/Fonts/simhei.ttf",              # 黑体
    "C:/Windows/Fonts/msyh.ttc",                # 微软雅黑
]


def load_font(size: int, prefer_handwrite: bool = False) -> ImageFont.FreeTypeFont:
    """加载字体，优先手写体"""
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
# 图像加载与预处理
# ============================================================

def load_and_prepare(image_path: str):
    """加载图片，返回裁切后的 PIL Image (RGBA)、OpenCV BGR 图和 alpha mask"""
    img = Image.open(image_path).convert("RGBA")
    w, h = img.size

    # 裁切为 3:4
    src_ratio = w / h
    if src_ratio > TARGET_RATIO:
        new_w = int(h * TARGET_RATIO)
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    else:
        new_h = int(w / TARGET_RATIO)
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))

    # 缩放到图片区域大小
    img_resized = img.resize((OUT_W, IMAGE_H), Image.LANCZOS)

    # 提取 alpha 通道作为人物 mask
    alpha = np.array(img_resized.split()[-1])

    # 转为 OpenCV BGR（无透明背景；透明区填白）
    img_rgb = img_resized.convert("RGB")
    img_cv = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    return img_resized, img_cv, gray, alpha


# ============================================================
# 轮廓与关键点检测
# ============================================================

def detect_silhouette(gray: np.ndarray, alpha: np.ndarray = None):
    """检测剪影轮廓，返回轮廓点和凸包

    Args:
        gray: 灰度图 (0-255)
        alpha: alpha 通道 (0-255)，非零 = 前景人物区域
    """
    h, w = gray.shape
    has_alpha = alpha is not None and np.min(alpha) < 250  # 有实际透明区域

    if has_alpha:
        # 有 alpha 通道 → 用 alpha 做人像 mask
        _, binary = cv2.threshold(alpha, 128, 255, cv2.THRESH_BINARY)
        fg_ratio = np.sum(binary > 0) / binary.size
        print(f"   α mask 前景占比 {fg_ratio:.1%}")
        if fg_ratio < 0.02:
            print(f"   α mask 前景过小，改用边缘检测")
            binary = _edge_based_mask(gray)
    else:
        # 无 alpha → 用 Canny 边缘 + 形态学提取主体轮廓
        print(f"   无透明通道，使用边缘检测提取主体")
        binary = _edge_based_mask(gray)

    # 确保二值图像中 255=前景
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)

    # 形态学清理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # 找最大轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("   ⚠ 未检测到轮廓，使用整图边界")
        # 回退: 使用整张图作为轮廓
        border = np.array([[[0, 0]], [[w-1, 0]], [[w-1, h-1]], [[0, h-1]]], dtype=np.int32)
        main_contour = border
    else:
        main_contour = max(contours, key=cv2.contourArea)
    print(f"   轮廓面积: {cv2.contourArea(main_contour):.0f}, 点数: {len(main_contour)}")

    # 凸包
    hull = cv2.convexHull(main_contour)

    # 凸缺陷
    hull_indices = cv2.convexHull(main_contour, returnPoints=False)
    defects = None
    if hull_indices is not None and len(hull_indices) > 3:
        defects = cv2.convexityDefects(main_contour, hull_indices)

    return main_contour, hull, defects, binary


def _edge_based_mask(gray: np.ndarray) -> np.ndarray:
    """基于 Canny 边缘的主体 Mask（无透明通道时使用）"""
    # 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny 边缘检测
    edges = cv2.Canny(blurred, 30, 120)

    # 膨胀连接边缘碎片
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilated = cv2.dilate(edges, kernel, iterations=3)

    # 填充闭合区域
    filled = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel, iterations=4)

    # 找最大连通区域作为主体
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    if num_labels > 1:
        # 排除背景（label 0），找最大区域
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        binary = (labels == largest_label).astype(np.uint8) * 255
    else:
        binary = filled

    fg_ratio = np.sum(binary > 0) / binary.size
    print(f"   边缘检测前景占比 {fg_ratio:.1%}")

    # 如果前景 > 80%，说明边缘检测没分离出主体，使用整图
    if fg_ratio > 0.80:
        # 回退：使用 Otsu 阈值分离亮/暗区
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # 取较小的区域作为前景（通常人物是较小/较亮区域）
        if np.sum(binary > 0) / binary.size > 0.5:
            binary = cv2.bitwise_not(binary)
        print(f"   回退 Otsu 前景占比 {np.sum(binary > 0) / binary.size:.1%}")

    return binary


def find_extremities(contour: np.ndarray, hull: np.ndarray, defects, h: int, w: int):
    """找身体关键点：极值点 + 凸缺陷 → 真实解剖地标"""
    points = {}
    contour_pts = contour.reshape(-1, 2)

    # 极值点（从凸包找）
    if hull is not None and len(hull) > 0:
        hull_pts = hull.reshape(-1, 2)
        points["top"] = tuple(hull_pts[np.argmin(hull_pts[:, 1])])
        points["bottom"] = tuple(hull_pts[np.argmax(hull_pts[:, 1])])
        points["left"] = tuple(hull_pts[np.argmin(hull_pts[:, 0])])
        points["right"] = tuple(hull_pts[np.argmax(hull_pts[:, 0])])
        points["hull_pts"] = hull_pts
    else:
        points["hull_pts"] = np.array([])

    # 质心
    M = cv2.moments(contour)
    if M["m00"] > 0:
        points["centroid"] = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
    else:
        points["centroid"] = (w // 2, h // 2)

    points["contour_pts"] = contour_pts

    # --- 凸缺陷排序 + 按 y 位置标记解剖地标 ---
    body_height = points.get("bottom", (0, h))[1] - points.get("top", (0, 0))[1]
    raw_defects = []
    if defects is not None and len(defects) > 0:
        for d in defects:
            s, e, f, depth = d[0]
            fp = tuple(contour[f][0])
            sp = tuple(contour[s][0])
            ep = tuple(contour[e][0])
            seg_len = math.hypot(sp[0] - ep[0], sp[1] - ep[1])
            if seg_len > 0:
                raw_defects.append({
                    "far": fp, "start": sp, "end": ep,
                    "depth": depth / 256.0,
                    "norm_depth": depth / (seg_len * 256.0),
                    "y": fp[1],
                })

    # 按归一化深度排序
    raw_defects.sort(key=lambda x: x["norm_depth"], reverse=True)

    # --- 从深缺陷中识别颈部、腋窝、腰部、膝窝 ---
    neck_pt = None; armpit_pt = None; waist_pt = None; knee_pt = None
    top_y = points.get("top", (0, 0))[1]
    bot_y = points.get("bottom", (0, h))[1]

    for d in raw_defects:
        rel_y = (d["y"] - top_y) / max(body_height, 1)
        if neck_pt is None and rel_y < 0.22 and d["norm_depth"] > 0.08:
            neck_pt = d; continue
        if armpit_pt is None and 0.15 < rel_y < 0.40 and d["norm_depth"] > 0.05:
            armpit_pt = d; continue
        if waist_pt is None and 0.35 < rel_y < 0.62 and d["norm_depth"] > 0.04:
            waist_pt = d; continue
        if knee_pt is None and 0.55 < rel_y < 0.85 and d["norm_depth"] > 0.03:
            knee_pt = d; continue

    # 回退：从宽度剖面找
    points["neck"] = neck_pt["far"] if neck_pt else None
    points["armpit"] = armpit_pt["far"] if armpit_pt else None
    points["waist_defect"] = waist_pt["far"] if waist_pt else None
    points["knee_defect"] = knee_pt["far"] if knee_pt else None
    points["all_defects"] = raw_defects

    if neck_pt:
        print(f"   ✓ 凸缺陷识别: 颈@{neck_pt['far']}")
    if armpit_pt:
        print(f"   ✓ 凸缺陷识别: 腋@{armpit_pt['far']}")
    if waist_pt:
        print(f"   ✓ 凸缺陷识别: 腰@{waist_pt['far']}")
    if knee_pt:
        print(f"   ✓ 凸缺陷识别: 膝@{knee_pt['far']}")

    return points


# ============================================================
# 几何体区域划分（凸缺陷驱动 + 轮廓拟合版）
# ============================================================

def estimate_body_zones(points: dict, binary: np.ndarray = None, h: int = 1120, w: int = 1200):
    """使用凸缺陷地标 + 宽度剖面分割身体，对每段轮廓拟合几何体"""

    top = points.get("top", (w // 2, 0))
    bottom = points.get("bottom", (w // 2, h))
    centroid = points.get("centroid", (w // 2, h // 2))
    contour_pts = points.get("contour_pts", np.array([]))

    body_height = max(bottom[1] - top[1], 50)

    # ---- 宽度剖面（每行的左右边界）----
    row_profile = []
    if binary is not None:
        for y in range(top[1], min(bottom[1] + 1, h)):
            fg = np.where(binary[y] > 0)[0]
            if len(fg) > 3:
                row_profile.append({
                    "y": y, "left": int(fg[0]), "right": int(fg[-1]),
                    "width": int(fg[-1] - fg[0]),
                    "center": int((fg[0] + fg[-1]) / 2),
                })

    # ---- 分割边界：颈 / 腰 ----
    neck_y = _find_narrowest(row_profile, top[1], body_height, 0.08, 0.25) or int(top[1] + body_height * 0.13)
    waist_y = _find_narrowest(row_profile, top[1], body_height, 0.30, 0.60) or int(top[1] + body_height * 0.48)

    # 凸缺陷膝点
    knee_defect = points.get("knee_defect")
    knee_y = knee_defect[1] if knee_defect else int(waist_y + body_height * 0.28)

    # ---- 方向判断 ----
    head_rows = [r for r in row_profile if r["y"] < neck_y]
    torso_rows = [r for r in row_profile if neck_y <= r["y"] <= waist_y]
    head_cx = int(np.mean([r["center"] for r in head_rows])) if head_rows else top[0]
    torso_cx = int(np.mean([r["center"] for r in torso_rows])) if torso_rows else centroid[0]
    facing_right = head_cx > torso_cx

    # ---- 从轮廓中提取各部位的点集 ----
    leftmost = points.get("left", (centroid[0] - 100, centroid[1]))
    rightmost = points.get("right", (centroid[0] + 100, centroid[1]))
    shoulder_y = neck_y + int(body_height * 0.03)

    zones = []

    # === 1. 头部：用实际轮廓点拟合椭圆 ===
    head_pts = contour_pts[contour_pts[:, 1] < neck_y] if len(contour_pts) > 0 else np.array([])
    if len(head_pts) >= 5:
        try:
            ellipse = cv2.fitEllipse(head_pts.astype(np.float32))
            # ellipse = ((cx, cy), (w, h), angle)
            zones.append({
                "id": 1, "name": "头部椭圆", "geo_type": "ellipse",
                "label": "头部 = 拟合椭圆",
                "desc": f"轮廓拟合椭圆，面朝{'右' if facing_right else '左'}",
                "center": (int(ellipse[0][0]), int(ellipse[0][1])),
                "axes": (int(ellipse[1][0] / 2), int(ellipse[1][1] / 2)),
                "angle": ellipse[2],
                "color_idx": 0,
            })
        except cv2.error:
            pass

    if not zones or zones[-1]["id"] != 1:
        head_w = max((r["width"] for r in head_rows), default=60)
        head_cy = top[1] + (neck_y - top[1]) // 2
        zones.append({
            "id": 1, "name": "头部椭圆", "geo_type": "ellipse",
            "label": "头部 = 椭圆",
            "desc": "头部包裹椭圆",
            "center": (head_cx, head_cy),
            "axes": (int(head_w * 0.5), int((neck_y - top[1]) * 0.5)),
            "angle": 0, "color_idx": 0,
        })

    # === 2. 躯干：用轮廓上下边界拟合四边形 ===
    torso_pts = contour_pts[(contour_pts[:, 1] >= neck_y) & (contour_pts[:, 1] <= waist_y)] if len(contour_pts) > 0 else np.array([])
    if len(torso_pts) >= 4:
        t_top = torso_pts[torso_pts[:, 1] < neck_y + body_height * 0.04]
        t_bot = torso_pts[torso_pts[:, 1] > waist_y - body_height * 0.04]
        tl = (int(t_top[:, 0].min()), neck_y) if len(t_top) > 0 else (torso_cx - 50, neck_y)
        tr = (int(t_top[:, 0].max()), neck_y) if len(t_top) > 0 else (torso_cx + 50, neck_y)
        bl = (int(t_bot[:, 0].min()), waist_y) if len(t_bot) > 0 else (torso_cx - 40, waist_y)
        br = (int(t_bot[:, 0].max()), waist_y) if len(t_bot) > 0 else (torso_cx + 40, waist_y)
    else:
        tl, tr = (torso_cx - 50, neck_y), (torso_cx + 50, neck_y)
        bl, br = (torso_cx - 40, waist_y), (torso_cx + 40, waist_y)

    zones.append({
        "id": 2, "name": "躯干四边形", "geo_type": "trapezoid",
        "label": "躯干 = 轮廓四边形",
        "desc": f"躯干侧影轮廓的四边包裹",
        "top_left": tl, "top_right": tr,
        "bottom_left": bl, "bottom_right": br,
        "color_idx": 1,
    })

    # === 3 & 4. 手臂：取躯干外侧的轮廓段，拟合狭长矩形 ===
    arm_top = neck_y
    arm_bot = int(waist_y - body_height * 0.03)

    # 前臂（身体前方）
    front_side_pts = contour_pts[(contour_pts[:, 0] > torso_cx) & (contour_pts[:, 1] >= arm_top) & (contour_pts[:, 1] <= arm_bot)] if facing_right else \
                     contour_pts[(contour_pts[:, 0] < torso_cx) & (contour_pts[:, 1] >= arm_top) & (contour_pts[:, 1] <= arm_bot)]
    if len(front_side_pts) >= 3:
        fx_min, fx_max = int(front_side_pts[:, 0].min()), int(front_side_pts[:, 0].max())
        fy_min, fy_max = int(front_side_pts[:, 1].min()), int(front_side_pts[:, 1].max())
        fc = ((fx_min + fx_max) // 2, (fy_min + fy_max) // 2)
        fw, fh = max(fx_max - fx_min, 20), max(fy_max - fy_min, 15)
        zones.append({
            "id": 3, "name": "前臂轮廓矩形", "geo_type": "rotated_rect",
            "label": "前臂 = 狭长矩形",
            "desc": f"向前伸展的手臂，轮廓拟合矩形",
            "center": fc, "size": (fw, fh), "angle": -15 if facing_right else 15,
            "color_idx": 2,
        })
    else:
        zones.append({
            "id": 3, "name": "前臂三角", "geo_type": "triangle",
            "label": "前臂 = 三角",
            "desc": "前伸臂",
            "vertices": [(torso_cx, shoulder_y),
                         rightmost if facing_right else leftmost,
                         (torso_cx + (15 if facing_right else -15), shoulder_y + 40)],
            "color_idx": 2,
        })

    # 后臂
    rear_side_pts = contour_pts[(contour_pts[:, 0] < torso_cx) & (contour_pts[:, 1] >= arm_top) & (contour_pts[:, 1] <= arm_bot)] if facing_right else \
                    contour_pts[(contour_pts[:, 0] > torso_cx) & (contour_pts[:, 1] >= arm_top) & (contour_pts[:, 1] <= arm_bot)]
    if len(rear_side_pts) >= 3:
        rx_min, rx_max = int(rear_side_pts[:, 0].min()), int(rear_side_pts[:, 0].max())
        ry_min, ry_max = int(rear_side_pts[:, 1].min()), int(rear_side_pts[:, 1].max())
        rc = ((rx_min + rx_max) // 2, (ry_min + ry_max) // 2)
        rw, rh = max(rx_max - rx_min, 20), max(ry_max - ry_min, 15)
        zones.append({
            "id": 4, "name": "后臂轮廓矩形", "geo_type": "rotated_rect",
            "label": "后臂 = 狭长矩形",
            "desc": f"向后摆动的手臂",
            "center": rc, "size": (rw, rh), "angle": 15 if facing_right else -15,
            "color_idx": 3,
        })
    else:
        zones.append({
            "id": 4, "name": "后臂三角", "geo_type": "triangle",
            "label": "后臂 = 三角",
            "desc": "后摆臂",
            "vertices": [(torso_cx, shoulder_y + 5),
                         leftmost if facing_right else rightmost,
                         (torso_cx + (-15 if facing_right else 15), shoulder_y + 40)],
            "color_idx": 3,
        })

    # === 5 & 6. 双腿：用膝点分割 ===
    leg_pts = contour_pts[contour_pts[:, 1] > waist_y] if len(contour_pts) > 0 else np.array([])
    if len(leg_pts) > 0:
        # 支撑腿 = 质心下方较直的部分
        support_x = torso_cx + (-5 if facing_right else 5)
        zones.append({
            "id": 5, "name": "支撑腿竖线", "geo_type": "line_segment",
            "label": "支撑腿 = 垂直轴",
            "desc": "承重腿，保持身体平衡",
            "start": (support_x, waist_y),
            "end": (support_x, bottom[1] - 5),
            "color_idx": 4, "line_width": 6,
        })

        # 滑动腿：用轮廓侧边点拟合弧线
        slide_x = rightmost[0] if facing_right else leftmost[0]
        slide_leg_pts = leg_pts[leg_pts[:, 0] > torso_cx + 10] if facing_right else leg_pts[leg_pts[:, 0] < torso_cx - 10]
        if len(slide_leg_pts) >= 5:
            # 在这些轮廓点上拟合一条弧
            arc_center, arc_radius = _fit_arc_to_points(slide_leg_pts)
            zones.append({
                "id": 6, "name": "滑动腿弧线 ⭐", "geo_type": "fitted_arc",
                "label": "滑动腿 = 拟合弧 ⭐",
                "desc": "太空步核心！轮廓拟合弧线 = 滑步错觉的来源",
                "arc_center": arc_center, "arc_radius": arc_radius,
                "arc_points": slide_leg_pts[:50].tolist(),  # 采样点用于绘制
                "color_idx": 5,
            })
        else:
            zones.append({
                "id": 6, "name": "滑动腿弧", "geo_type": "arc",
                "label": "滑动腿 = 弧线 ⭐",
                "desc": "后滑腿的弧线轨迹",
                "arc_center": (torso_cx + (-30 if facing_right else 30), knee_y),
                "arc_start": (torso_cx, waist_y),
                "arc_end": (slide_x, bottom[1]),
                "arc_radius": int(body_height * 0.28),
                "color_idx": 5,
            })

    # === 7. 重心垂线 ===
    zones.append({
        "id": 7, "name": "重心垂线", "geo_type": "gravity_line",
        "label": "重心线",
        "desc": "头顶→脚底，判断平衡",
        "start": (top[0], top[1]), "end": (bottom[0], bottom[1]),
        "color_idx": 6,
    })

    # === 8. 肩线 ===
    sw = int(abs(rightmost[0] - leftmost[0]) * 0.55)
    smx = (rightmost[0] + leftmost[0]) // 2
    zones.append({
        "id": 8, "name": "肩部动势线", "geo_type": "angle_line",
        "label": "肩线 = 动势",
        "desc": "肩膀倾斜 = 舞姿律动方向",
        "start": (smx - sw, shoulder_y), "end": (smx + sw, shoulder_y),
        "color_idx": 7,
    })

    # === 9. 骨盆弧 ===
    hip_y = waist_y + int(body_height * 0.03)
    hip_w = int(body_height * 0.10)
    zones.append({
        "id": 9, "name": "骨盆弧", "geo_type": "arc",
        "label": "骨盆弧 = 旋转轴",
        "desc": "骨盆弧决定下半身运动轨迹",
        "arc_center": (torso_cx, hip_y),
        "arc_start": (torso_cx - hip_w, hip_y),
        "arc_end": (torso_cx + hip_w, hip_y),
        "arc_radius": hip_w,
        "color_idx": 8,
    })

    print(f"   分解为 {len(zones)} 个几何体 (轮廓拟合版)")
    return zones


def _find_narrowest(profile: list, top_y: int, body_h: int, lo: float, hi: float):
    """在宽度剖面中 [lo, hi] 范围内找最窄 y"""
    if not profile:
        return None
    candidates = [(r["y"], r["width"]) for r in profile
                  if top_y + body_h * lo < r["y"] < top_y + body_h * hi]
    return min(candidates, key=lambda x: x[1])[0] if candidates else None


def _fit_arc_to_points(pts: np.ndarray):
    """对一组点拟合圆弧，返回 (center, radius)"""
    if len(pts) < 3:
        return ((0, 0), 100)
    # 用前中后三点近似圆
    p1 = pts[0]
    p2 = pts[len(pts) // 2]
    p3 = pts[-1]
    # 三点定圆
    try:
        center, radius = _circle_from_three_points(p1, p2, p3)
        return ((int(center[0]), int(center[1])), int(radius))
    except (ValueError, ZeroDivisionError):
        cx = int(np.mean(pts[:, 0]))
        cy = int(np.mean(pts[:, 1]))
        r = int(np.max(np.sqrt((pts[:, 0] - cx)**2 + (pts[:, 1] - cy)**2)))
        return ((cx, cy), r)


def _circle_from_three_points(p1, p2, p3):
    """三点定圆：返回 (center, radius)"""
    (x1, y1), (x2, y2), (x3, y3) = p1, p2, p3
    d = 2 * (x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2))
    if abs(d) < 1e-9:
        raise ValueError("三点共线")
    ux = ((x1*x1 + y1*y1)*(y2-y3) + (x2*x2 + y2*y2)*(y3-y1) + (x3*x3 + y3*y3)*(y1-y2)) / d
    uy = ((x1*x1 + y1*y1)*(x3-x2) + (x2*x2 + y2*y2)*(x1-x3) + (x3*x3 + y3*y3)*(x2-x1)) / d
    r = math.hypot(ux - x1, uy - y1)
    return ((ux, uy), r)


# ============================================================
# 绘制函数
# ============================================================

def draw_geometry_overlay(draw: ImageDraw.ImageDraw, zones: list, img_w: int, img_h: int):
    """在图片区域绘制几何色块叠加"""
    for zone in zones:
        color = GEO_COLORS[zone["color_idx"]]
        geo_type = zone["geo_type"]

        if geo_type == "ellipse":
            cx, cy = zone["center"]
            rx, ry = zone["axes"]
            draw.ellipse(
                (cx - rx, cy - ry, cx + rx, cy + ry),
                fill=color, outline=(255, 255, 255, 200), width=3,
            )

        elif geo_type == "trapezoid":
            pts = [
                zone["top_left"], zone["top_right"],
                zone["bottom_right"], zone["bottom_left"]
            ]
            draw.polygon(pts, fill=color, outline=(255, 255, 255, 200))

        elif geo_type == "triangle":
            pts = zone["vertices"]
            draw.polygon(pts, fill=color, outline=(255, 255, 255, 200))

        elif geo_type == "rotated_rect":
            cx, cy = zone["center"]
            fw, fh = zone["size"]
            angle = math.radians(zone.get("angle", 0))
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            hw, hh = fw / 2, fh / 2
            corners = [
                (cx + hw*cos_a - hh*sin_a, cy + hw*sin_a + hh*cos_a),
                (cx - hw*cos_a - hh*sin_a, cy - hw*sin_a + hh*cos_a),
                (cx - hw*cos_a + hh*sin_a, cy - hw*sin_a - hh*cos_a),
                (cx + hw*cos_a + hh*sin_a, cy + hw*sin_a - hh*cos_a),
            ]
            draw.polygon([(int(x), int(y)) for x, y in corners],
                         fill=color, outline=(255, 255, 255, 200))

        elif geo_type in ("line_segment", "gravity_line", "angle_line"):
            draw.line(
                (zone["start"], zone["end"]),
                fill=color[:3] + (220,),
                width=zone.get("line_width", 4),
            )

        elif geo_type == "fitted_arc":
            cx, cy = zone["arc_center"]
            r = zone["arc_radius"]
            pts = zone.get("arc_points", [])
            if pts and len(pts) >= 2:
                pts_tuples = [(int(p[0]), int(p[1])) for p in pts[:80]]
                draw.line(pts_tuples, fill=color[:3] + (220,), width=5)
            draw.arc((cx-r, cy-r, cx+r, cy+r), 0, 360, fill=color[:3] + (80,), width=1)

        elif geo_type == "arc":
            cx, cy = zone["arc_center"]
            r = zone["arc_radius"]
            sx, sy = zone["arc_start"]
            ex, ey = zone["arc_end"]
            start_angle = math.degrees(math.atan2(cy - sy, sx - cx)) % 360
            end_angle = math.degrees(math.atan2(cy - ey, ex - cx)) % 360
            if end_angle < start_angle:
                end_angle += 360
            for dr in range(-2, 3):
                draw.arc(
                    (cx - r + dr, cy - r + dr, cx + r - dr, cy + r - dr),
                    int(start_angle), int(end_angle),
                    fill=color[:3] + (200,), width=3,
                )


def draw_guide_lines(draw: ImageDraw.ImageDraw, zones: list, img_h: int):
    """绘制辅助虚线"""
    for zone in zones:
        if zone["geo_type"] == "gravity_line":
            # 重心线用虚线
            sx, sy = zone["start"]
            ex, ey = zone["end"]
            dash_len = 12
            gap = 8
            total = math.sqrt((ex - sx) ** 2 + (ey - sy) ** 2)
            if total == 0:
                continue
            dx = (ex - sx) / total
            dy = (ey - sy) / total
            pos = 0.0
            while pos < total:
                x1 = sx + dx * pos
                y1 = sy + dy * pos
                x2 = sx + dx * min(pos + dash_len, total)
                y2 = sy + dy * min(pos + dash_len, total)
                draw.line(
                    (int(x1), int(y1), int(x2), int(y2)),
                    fill=(255, 255, 255, 160), width=2,
                )
                pos += dash_len + gap

        elif zone["geo_type"] == "arc":
            # 给核心弧线加放射状辅助线
            cx, cy = zone["arc_center"]
            r = zone["arc_radius"]
            color = GEO_COLORS[zone["color_idx"]]
            for angle_deg in range(
                int(zone.get("key_angle", 0)) - 20,
                int(zone.get("key_angle", 0)) + 60,
                15,
            ):
                rad = math.radians(angle_deg)
                ex = cx + int(r * 0.65 * math.cos(rad))
                ey = cy - int(r * 0.65 * math.sin(rad))
                draw.line(
                    (cx, cy, ex, ey),
                    fill=color[:3] + (80,), width=1,
                )


def draw_numbered_dots(draw: ImageDraw.ImageDraw, zones: list):
    """在几何体上绘制编号圆点"""
    for zone in zones:
        zid = zone["id"]
        geo_type = zone["geo_type"]
        color = GEO_COLORS[zone["color_idx"]]

        # 根据类型确定圆点位置
        if geo_type == "ellipse" or geo_type == "rotated_rect":
            x, y = zone["center"]
        elif geo_type == "trapezoid":
            x = (zone["top_left"][0] + zone["top_right"][0] +
                 zone["bottom_left"][0] + zone["bottom_right"][0]) // 4
            y = (zone["top_left"][1] + zone["top_right"][1] +
                 zone["bottom_left"][1] + zone["bottom_right"][1]) // 4
        elif geo_type == "triangle":
            verts = zone["vertices"]
            x, y = verts[1]
        elif geo_type in ("line_segment", "gravity_line", "angle_line"):
            x = (zone["start"][0] + zone["end"][0]) // 2
            y = (zone["start"][1] + zone["end"][1]) // 2
        elif geo_type in ("arc", "fitted_arc"):
            cx, cy = zone["arc_center"]
            r = zone["arc_radius"]
            x, y = cx + r // 2, cy - r // 2
        else:
            x, y = zone.get("center", (OUT_W // 2, 300))

        # 画圆点
        r = 22
        draw.ellipse(
            (x - r, y - r, x + r, y + r),
            fill=color[:3] + (210,),
            outline=(255, 255, 255, 240), width=3,
        )
        font = load_font(16)
        num_str = str(zid)
        bbox = font.getbbox(num_str)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(
            (x - tw // 2, y - th // 2 - 1),
            num_str, font=font, fill=(255, 255, 255),
        )


def draw_title_badge(draw: ImageDraw.ImageDraw, img_w: int, text: str):
    """左上角标题标签"""
    badge_w, badge_h = 300, 48
    margin = 20
    draw.rounded_rectangle(
        (margin, margin, margin + badge_w, margin + badge_h),
        radius=14, fill=(0, 0, 0, 160),
    )
    font = load_font(22)
    draw.text((margin + 20, margin + 10), text, font=font, fill=(255, 255, 255))


# ============================================================
# 底部分析面板
# ============================================================

def render_panel(draw: ImageDraw.ImageDraw, zones: list):
    """绘制底部说明面板"""
    px, py = 20, IMAGE_H + 12
    pw, ph = OUT_W - 40, PANEL_H - 24

    # 面板背景
    draw.rounded_rectangle(
        (px, py, px + pw, py + ph),
        radius=28, fill=(252, 250, 245, 248),
        outline=(200, 190, 175, 80), width=2,
    )

    # ---- 标题 ----
    title_font = load_font(28, prefer_handwrite=True)
    subtitle_font = load_font(15)
    draw.text((px + 30, py + 22), "色感拆解 · 几何节奏分析", font=title_font, fill=TEXT_DARK)
    draw.text(
        (px + 370, py + 32),
        "对照图片编号 → 理解每个几何体的运动含义",
        font=subtitle_font, fill=TEXT_SOFT,
    )

    # 分隔线
    sep_y = py + 68
    draw.line((px + 30, sep_y, px + pw - 30, sep_y), fill=(200, 190, 175, 100), width=1)

    # ---- 左半区：几何体图例 ----
    legend_top = sep_y + 16
    geo_icons = ["●", "◆", "▲", "◼", "▬", "⌒", "┃", "╱", "⌒"]
    body_font = load_font(17)
    small_font = load_font(13)

    for i, zone in enumerate(zones):
        col_idx = zone["color_idx"]
        color_rgb = GEO_COLORS[col_idx][:3]

        row = i % 5
        col = i // 5

        lx = px + 30 + col * 380
        ly = legend_top + row * 68

        # 色块
        draw.rectangle((lx, ly + 4, lx + 28, ly + 32), fill=color_rgb + (220,),
                       outline=(255, 255, 255, 180), width=1)

        # 图标 + 编号
        draw.text((lx + 36, ly + 2), f"{geo_icons[i]} {zone['id']}", font=body_font, fill=TEXT_DARK)

        # 名称
        draw.text((lx + 72, ly + 2), zone["label"], font=body_font, fill=TEXT_MID)

        # 描述
        draw.text((lx + 36, ly + 26), zone["desc"], font=small_font, fill=TEXT_SOFT)

    # ---- 右半区：关键洞察 ----
    insight_x = px + pw - 340
    insight_y = legend_top

    insight_font = load_font(18, prefer_handwrite=True)
    insight_body = load_font(15)

    draw.text((insight_x, insight_y), "💡 几何节奏密钥", font=insight_font, fill=TEXT_DARK)

    insights = [
        ("三角形", "肩膀与手臂的尖锐角度产生动势张力"),
        ("圆弧线", "滑动腿的弧线是太空步'滑动感'的本质"),
        ("垂直线", "重心线穿过质心，保持单脚平衡"),
        ("梯形", "躯干的倒梯形结构引导力量传导"),
        ("角度呼应", "肩线倾斜 ≈ 骨盆倾斜，形成韵律对位"),
    ]

    for j, (keyword, detail) in enumerate(insights):
        iy = insight_y + 34 + j * 36
        keyword_color = {
            "三角形": ACCENT_WARM,
            "圆弧线": ACCENT_COOL,
            "垂直线": ACCENT_PURPLE,
            "梯形": (28, 126, 214),
            "角度呼应": ACCENT_YELLOW,
        }.get(keyword, TEXT_DARK)

        draw.text((insight_x, iy), f"▸ ", font=insight_body, fill=TEXT_SOFT)
        draw.text((insight_x + 18, iy), keyword, font=insight_body, fill=keyword_color)
        draw.text((insight_x + 18 + len(keyword) * 17, iy), f"：{detail}", font=insight_body, fill=TEXT_MID)

    # ---- 底部分隔 + 总结语 ----
    bottom_line_y = py + ph - 40
    draw.line((px + 30, bottom_line_y, px + pw - 30, bottom_line_y), fill=(200, 190, 175, 100), width=1)

    summary = "几何是姿态的骨架，色彩是情绪的皮肤 —— 看懂节奏，就能画出自带 BGM 的线条。"
    draw.text((px + 30, bottom_line_y + 10), summary, font=load_font(15), fill=TEXT_SOFT)


# ============================================================
# 主渲染
# ============================================================

def render(image_path: str, output_path: str = None):
    """主入口"""

    print(f"\n🎨 色感拆解 · 几何节奏分析")
    print(f"   图片: {image_path}\n")

    # 1. 加载
    print("📐 加载与预处理...")
    img_rgba, img_cv, gray, alpha = load_and_prepare(image_path)

    # 2. 轮廓检测
    print("🔍 检测剪影轮廓...")
    contour, hull, defects, binary = detect_silhouette(gray, alpha)
    if contour is None:
        print("❌ 未检测到有效轮廓，使用备选几何")
        contour_points = None
    else:
        contour_points = contour.reshape(-1, 2)
        print(f"   轮廓点数: {len(contour_points)}")

    # 3. 关键点
    print("📍 定位关键点...")
    points = find_extremities(contour, hull, defects, IMAGE_H, OUT_W)
    print(f"   头顶: {points.get('top')}, 脚底: {points.get('bottom')}")
    print(f"   质心: {points.get('centroid')}")

    # 4. 几何分区
    print("📐 几何体分解...")
    zones = estimate_body_zones(points, binary, IMAGE_H, OUT_W)
    print(f"   分解为 {len(zones)} 个几何体")

    # 5. 构建画布
    print("🎨 渲染叠加层...")
    canvas = Image.new("RGBA", (OUT_W, OUT_H), PANEL_BG + (255,))
    canvas.paste(img_rgba, (0, 0))

    # 几何色块层
    overlay = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw_geometry_overlay(ImageDraw.Draw(overlay), zones, OUT_W, IMAGE_H)
    canvas = Image.alpha_composite(canvas, overlay)

    # 辅助线层
    guide_layer = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw_guide_lines(ImageDraw.Draw(guide_layer), zones, IMAGE_H)
    canvas = Image.alpha_composite(canvas, guide_layer)

    # 编号圆点层
    dot_layer = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw_numbered_dots(ImageDraw.Draw(dot_layer), zones)
    canvas = Image.alpha_composite(canvas, dot_layer)

    # 标题标签
    title_layer = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw_title_badge(ImageDraw.Draw(title_layer), OUT_W, "🎬 色感拆解 Skill")
    canvas = Image.alpha_composite(canvas, title_layer)

    # 底部面板
    panel_layer = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    render_panel(ImageDraw.Draw(panel_layer), zones)
    canvas = Image.alpha_composite(canvas, panel_layer)

    # 6. 导出
    if output_path is None:
        output_path = os.path.splitext(image_path)[0] + "_色感拆解.jpg"

    final = canvas.convert("RGB")
    final.save(output_path, "JPEG", quality=95)
    print(f"\n✅ 已保存: {output_path}")

    return output_path, zones


# ============================================================
# CLI
# ============================================================

def main():
    if len(sys.argv) < 2:
        print("用法: python color_gesture_breakdown.py <图片路径> [--output result.jpg]")
        print("示例: python color_gesture_breakdown.py mj_moonwalk.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"❌ 找不到文件: {image_path}")
        sys.exit(1)

    output_path = None
    args = sys.argv[2:]
    i = 0
    while i < len(args):
        if args[i] == "--output" and i + 1 < len(args):
            output_path = args[i + 1]
            i += 2
        else:
            i += 1

    render(image_path, output_path)


if __name__ == "__main__":
    main()
