# -*- coding: utf-8 -*-
"""
任务二：识别图像中的【装甲板灯条】并框选（方法不限）。

思路（OpenCV 传统视觉流程，赛队常用的灯条识别思路）：
    1. BGR -> HSV，对“高亮 + 暖色（橙红）”做阈值分割：
       灯条是强发光体，V 高、S 高、H 落在橙红区间（0~40 或 160~179）；
    2. 形态学开/闭运算去掉噪点、连通断裂的灯条；
    3. 轮廓 -> cv2.minAreaRect 最小外接旋转矩形，得到灯条的 中心/尺寸/倾角；
       按【面积、长边长度、长宽比（细长竖直）】三个条件筛掉反光、灯带、杂散光斑；
    4. 灯条配对成装甲板：两块灯条的 高度接近、中心高度接近、间距与灯条高度成比例、
       倾角接近，则配成一对，用两块灯条的外包矩形框出整块装甲板；
    5. 输出：绿色框 = 单根灯条（默认只画这个）。
       配对逻辑仍然保留，加 --armor 参数才会额外用红框框出整块装甲板。

用法：
    python task2_armor_bars.py --image ../3.jpg --out ../results/task2_result.png
"""

import argparse
import itertools
import os

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# 阈值与过滤参数（都集中在文件顶部，方便调参）
# ----------------------------------------------------------------------------
RED_MINUS_BLUE = 80      # 红通道比蓝通道至少高这么多 -> 暖色/橙红发光
RED_MIN_VALUE = 130      # 红通道本身的亮度下限（太暗的红色反光不要）
BLUR_KSIZE = 3           # 分割前做一次轻度高斯，压掉传感器噪点

MIN_AREA = 60.0          # 轮廓最小面积(px^2)
MIN_LONG_SIDE = 25.0     # 灯条长边最小值(px)
MIN_ASPECT = 2.0         # 灯条长宽比下限（细长）
MIN_MEAN_RED = 180.0     # 轮廓内红通道均值下限：真灯条自发光≈220，地面反光≈146

# 配对约束
PAIR_HEIGHT_RATIO = 1.6  # 两根灯条高度比上限
PAIR_CY_TOL = 0.55       # 中心高度差 <= 该比例 * 平均灯条高度
PAIR_GAP_MIN = 0.45      # 灯条间距 >= 该比例 * 平均灯条高度
PAIR_GAP_MAX = 3.2       # 灯条间距 <= 该比例 * 平均灯条高度
PAIR_ANGLE_TOL = 15.0    # 倾角差上限(度)

BAR_COLOR = (0, 255, 0)      # 单根灯条：绿色
ARMOR_COLOR = (0, 0, 255)    # 装甲板：红色


def warm_bright_mask(bgr):
    """高亮暖色掩膜：灯条是红色自发光体。

    用通道关系而不是纯 HSV：灯条中心过曝后偏白，饱和度 S 会掉到很低，
    只用 HSV 的 S 阈值会把灯条中间挖空（只剩一圈轮廓）。这里改成
        R - B > RED_MINUS_BLUE  且  R > RED_MIN_VALUE
    既抓住“红远大于蓝”的暖色发光，又保留过曝的白色芯部，
    同时天然排除蓝/绿 LED 与冷色高光。
    """
    img = cv2.GaussianBlur(bgr, (BLUR_KSIZE, BLUR_KSIZE), 0).astype(np.int16)
    b, g, r = cv2.split(img)
    cond = ((r - b > RED_MINUS_BLUE) & (r > RED_MIN_VALUE)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    cond = cv2.morphologyEx(cond, cv2.MORPH_CLOSE, kernel, iterations=1)  # 填过曝空洞/断裂
    cond = cv2.morphologyEx(cond, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))  # 去散点
    return cond


def detect_bars(bgr):
    """检出所有候选灯条，返回 dict 列表（含 minAreaRect 结果与端点）。"""
    mask = warm_bright_mask(bgr)
    red = bgr[:, :, 2].astype(np.float32)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bars = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA:
            continue

        # 亮度过滤：轮廓内红通道均值。灯条本身是强光源，过曝；
        # 地面/车体上的红色反光只是被照亮的暗面，均值明显偏低 -> 在这里被剔除。
        solid = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(solid, [cnt], -1, 255, -1)
        mean_red = float(cv2.mean(red, mask=solid)[0])
        if mean_red < MIN_MEAN_RED:
            continue

        (cx, cy), (w, h), ang = cv2.minAreaRect(cnt)
        # 归一化：让 h 表示长边、w 表示短边，倾角统一到 [-45, 45]
        if w > h:
            w, h = h, w
            ang += 90.0
        while ang > 45.0:
            ang -= 90.0
        while ang < -45.0:
            ang += 90.0
        if h < MIN_LONG_SIDE or w <= 0:
            continue
        if h / w < MIN_ASPECT:          # 不够细长 -> 反光斑/横向灯带
            continue
        bars.append({
            "center": (float(cx), float(cy)),
            "size": (float(w), float(h)),
            "angle": float(ang),
            "area": float(area),
            "rect": ((cx, cy), (w, h), ang),
        })
    bars.sort(key=lambda b: b["center"][0])
    return bars, mask


def pair_bars(bars):
    """按几何约束把灯条两两配对成装甲板，返回 [(i, j, score)]，同一灯条只用一次。"""
    cand = []
    for i, j in itertools.combinations(range(len(bars)), 2):
        a, b = bars[i], bars[j]
        ha, hb = a["size"][1], b["size"][1]
        h_avg = (ha + hb) / 2.0
        h_ratio = max(ha, hb) / min(ha, hb)
        dy = abs(a["center"][1] - b["center"][1])
        # 两根灯条在水平方向上的净间距（扣掉各自半宽）
        gap = abs(a["center"][0] - b["center"][0]) - (a["size"][0] + b["size"][0]) / 2.0
        dang = abs(a["angle"] - b["angle"])

        if h_ratio > PAIR_HEIGHT_RATIO:
            continue
        if dy > PAIR_CY_TOL * h_avg:
            continue
        if not (PAIR_GAP_MIN * h_avg <= gap <= PAIR_GAP_MAX * h_avg):
            continue
        if dang > PAIR_ANGLE_TOL:
            continue

        # 打分：越小越好（高度差、高度比误差、倾角差、间距偏离理想值的程度）
        gap_ideal = 1.6 * h_avg
        score = (dy / h_avg) + (h_ratio - 1.0) + dang / 30.0 + abs(gap - gap_ideal) / h_avg
        cand.append((score, i, j))

    cand.sort(key=lambda t: t[0])
    used, pairs = set(), []
    for score, i, j in cand:          # 贪心：先满足最像一对的
        if i in used or j in used:
            continue
        used.update((i, j))
        pairs.append((i, j, score))
    return pairs


def armor_box_from_pair(a, b, pad=0.35):
    """由两根灯条的外接点求装甲板外包矩形（沿灯条长度方向略作外扩）。"""
    pts = []
    for bar in (a, b):
        pts.extend(cv2.boxPoints(bar["rect"]))
    pts = np.array(pts, dtype=np.float32)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    # 外扩：装甲板在灯条上下通常还有一点边
    pad_y = pad * max(a["size"][1], b["size"][1])
    pad_x = 0.15 * max(a["size"][0], b["size"][0])
    return (int(round(x0 - pad_x)), int(round(y0 - pad_y)),
            int(round(x1 - x0 + 2 * pad_x)), int(round(y1 - y0 + 2 * pad_y)))


def draw_bar(img, bar):
    box = cv2.boxPoints(bar["rect"])
    box = np.round(box).astype(np.int32)
    cv2.drawContours(img, [box], 0, BAR_COLOR, 2, cv2.LINE_AA)
    return box


def detect(image_path, out_path, verbose=True, save_debug=True, draw_armor=False):
    """draw_armor=False（默认）：只框灯条；True 时额外用红框框出配对成功的整块装甲板。"""
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError("读不到图像: %s" % image_path)

    bars, mask = detect_bars(img)
    pairs = pair_bars(bars)

    canvas = img.copy()
    for bar in bars:                       # 画每根灯条（绿框）
        draw_bar(canvas, bar)

    armors = []
    for i, j, score in pairs:              # 配对结果只记录，默认不画到图上
        x, y, w, h = armor_box_from_pair(bars[i], bars[j])
        armors.append({"box": (x, y, w, h), "score": round(score, 3),
                       "bars": [i, j]})
        if draw_armor:
            cv2.rectangle(canvas, (x, y), (x + w, y + h), ARMOR_COLOR, 2, cv2.LINE_AA)
            cv2.putText(canvas, "armor", (x, max(y - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, ARMOR_COLOR, 1, cv2.LINE_AA)

    # 结果：原图分辨率 + 2 倍放大版（原图偏暗，放大看得清）
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    cv2.imwrite(out_path, canvas)
    base, _ = os.path.splitext(out_path)
    cv2.imwrite("%s_x2.jpg" % base,
                cv2.resize(canvas, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    if save_debug:
        cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(out_path)),
                                 "task2_mask.png"), mask)

    if verbose:
        print("候选灯条 %d 根：" % len(bars))
        for k, b in enumerate(bars):
            print("  #%d center=(%.1f, %.1f) size=(%.1f, %.1f) angle=%.1f"
                  % (k, b["center"][0], b["center"][1],
                     b["size"][0], b["size"][1], b["angle"]))
        print("配成装甲板 %d 组：" % len(armors))
        for k, a in enumerate(armors):
            print("  #%d bars=%s box=%s score=%.3f"
                  % (k, a["bars"], a["box"], a["score"]))

    return canvas, bars, armors


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="任务二：识别装甲板灯条并框选")
    ap.add_argument("--image", default=os.path.join(here, "..", "3.jpg"), help="输入图像")
    ap.add_argument("--out", default=os.path.join(here, "..", "results", "task2_result.png"),
                    help="输出图像")
    ap.add_argument("--quiet", action="store_true", help="不打印检测明细")
    ap.add_argument("--armor", action="store_true",
                    help="额外用红框框出配对成功的整块装甲板（默认关闭，只框灯条）")
    args = ap.parse_args()

    detect(args.image, args.out, verbose=not args.quiet, draw_armor=args.armor)
    print("已保存结果图:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
