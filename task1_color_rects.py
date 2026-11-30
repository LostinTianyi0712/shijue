# -*- coding: utf-8 -*-
"""
任务一：在指定图像中分别用【黄色】框出蓝色矩形区域、【绿色】框出红色矩形区域。

思路（纯 OpenCV 传统视觉，不训练模型）：
    1. BGR -> HSV，HSV 对光照/亮度变化更稳；
    2. 蓝色、红色各做一次 inRange 阈值分割，得到两张二值掩膜；
    3. 形态学开运算去噪（去掉 JPEG/渲染产生的小毛刺）+ 闭运算填补内部空洞；
    4. 对每个掩膜取外轮廓，用 cv2.minAreaRect 求最小外接旋转矩形；
       按面积过滤掉噪点，再以 4 个顶点画出旋转框；
    5. 蓝色目标画黄色框 (0,255,255)，红色目标画绿色框 (0,255,0)。

用法：
    python task1_color_rects.py --image ../2.png --out ../results/task1_result.png
"""

import argparse
import os

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# HSV 颜色区间（OpenCV 的 H 取值 0~179）
# ----------------------------------------------------------------------------
COLOR_RANGES = {
    # 蓝色：H 约 120
    "blue": [((100, 80, 60), (140, 255, 255))],
    # 红色：H 跨越 0 点，需要两段
    "red": [((0, 80, 60), (10, 255, 255)), ((170, 80, 60), (179, 255, 255))],
}

# 目标 -> 画框颜色 (B, G, R)
BOX_COLORS = {
    "blue": (0, 255, 255),   # 黄色框
    "red": (0, 255, 0),      # 绿色框
}


def build_mask(hsv, ranges):
    """按给定的 HSV 区间清单生成二值掩膜，并做形态学去噪。"""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)    # 去小噪点
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)   # 补内部空洞
    return mask


def find_rotated_rects(mask, min_area=60.0):
    """返回掩膜里所有面积达标的轮廓的最小外接旋转矩形 [(center,(w,h),angle), ...]。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        rect = cv2.minAreaRect(cnt)
        # 再把宽高归一化：让 (w,h) 中 h 总是长边，便于后面读参数
        (cx, cy), (w, h), ang = rect
        rects.append(((cx, cy), (w, h), ang, area))
    return rects


def draw_box(img, rect, color, thickness=2):
    """按最小外接旋转矩形画框。"""
    (cx, cy), (w, h), ang, _ = rect
    box = cv2.boxPoints(((cx, cy), (w, h), ang))
    box = np.round(box).astype(np.int32)
    cv2.drawContours(img, [box], 0, color, thickness, cv2.LINE_AA)
    return box


def detect(image_path, out_path, scale=4, min_area=60.0, verbose=True):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError("读不到图像: %s" % image_path)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    canvas = img.copy()
    report = {}

    for color_name, ranges in COLOR_RANGES.items():
        mask = build_mask(hsv, ranges)
        rects = find_rotated_rects(mask, min_area=min_area)
        # 面积从大到小，画框顺序更符合直觉
        rects.sort(key=lambda r: -r[3])

        report[color_name] = []
        for rect in rects:
            box = draw_box(canvas, rect, BOX_COLORS[color_name], thickness=2)
            (cx, cy), (w, h), ang, area = rect
            report[color_name].append(
                {"center": (round(float(cx), 1), round(float(cy), 1)),
                 "size": (round(float(w), 1), round(float(h), 1)),
                 "angle": round(float(ang), 1),
                 "area": round(float(area), 1),
                 "box": box.tolist()}
            )
        if verbose:
            print("[%s] 检出 %d 个区域 -> 框色 %s"
                  % (color_name, len(rects), BOX_COLORS[color_name]))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    cv2.imwrite(out_path, canvas)

    # 原图太小（253x134），额外存一张放大版方便查看，不改变框的语义
    if scale and scale > 1:
        big = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        base, ext = os.path.splitext(out_path)
        cv2.imwrite("%s_x%d%s" % (base, scale, ext), big)

    return canvas, report


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="任务一：黄色框出蓝色矩形，绿色框出红色矩形")
    ap.add_argument("--image", default=os.path.join(here, "..", "2.png"), help="输入图像")
    ap.add_argument("--out", default=os.path.join(here, "..", "results", "task1_result.png"),
                    help="输出图像")
    ap.add_argument("--scale", type=int, default=4, help="额外保存的放大倍数（1=不放大）")
    ap.add_argument("--min-area", type=float, default=60.0, help="轮廓最小面积")
    args = ap.parse_args()

    detect(args.image, args.out, scale=args.scale, min_area=args.min_area)
    print("已保存结果图:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
