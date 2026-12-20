"""Rebuild the four briefing graphics: python draw.py /path/to/NotoSansCJKsc-Regular.otf (Pillow)."""

import csv
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev
import sys

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
INK, SUB, LINE = "#102F45", "#415F70", "#CFDDDF"
SEA, BRICK, BLUE = "#006E64", "#AF471C", "#265BA1"
PAPER, TINT = "#FAFCFB", "#E4F2EE"


def table(name):
    with (ROOT / "data" / f"{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


@lru_cache
def font(size):
    return ImageFont.truetype(sys.argv[1], size)


class Plate:
    def __init__(self, title, tag, height):
        self.image = Image.new("RGB", (1600, height), PAPER)
        self.d = ImageDraw.Draw(self.image)
        self.d.rectangle((0, 0, 15, 150), SEA)
        self.label(65, 48, "SLA–LLM    /    " + tag, 31, SEA, bold=1)
        self.label(65, 124, title, 51, bold=1)

    def label(self, x, y, text, size=34, color=INK, anchor="lm", bold=0):
        self.d.text((x, y), text, fill=color, font=font(size), anchor=anchor, stroke_width=bold)

    def mark(self, x, y, color, square=False, radius=13):
        box = (x - radius, y - radius, x + radius, y + radius)
        if square:
            self.d.rectangle(box, color)
        else:
            self.d.ellipse(box, color)

    def save(self, name):
        self.image.save(ROOT / f"{name}.png", optimize=True)


def primary():
    rows = table("main")
    c = Plate("换版后第一步，直接统计在 8 次训练中损失都更低", "01     主实验", 940)
    c.label(66, 212, "训练种子", 32, SUB)
    c.label(1515, 212, "两组差值", 32, SUB, "rm")
    for x, name, color in [(405, "直接统计", BLUE), (790, "过程分解", BRICK)]:
        c.mark(x, 212, color, color == BRICK)
        c.label(x + 32, 212, name, 34, color, bold=1)
    for i in range(5):
        x = 260 + i * 250
        c.d.line((x, 256, x, 802), LINE, 2)
        c.label(x, 835, f"{0.32 + 0.045*i:.3f}", 30, SUB, "mm")
    for i, row in enumerate(rows):
        y = 290 + i * 68
        a, b = (260 + (float(row[k]) - 0.32) * 1000 / 0.18 for k in ("direct", "process"))
        c.d.line((a, y, b, y), "#92A8AF", 6)
        c.mark(a, y, BLUE)
        c.mark(b, y, BRICK, True)
        c.label(158, y, row["training"], 32, INK, "mm")
        c.label(1515, y, f"{float(row['delta']):+.4f}", 34, BLUE, "rm")
    c.label(800, 902, "单步遗憾（参考轮，越低越好）     ·     差值 = 直接统计 − 过程分解", 32, SUB, "mm")
    c.save("main")


def reset():
    rows = table("reset")
    c = Plate("清空组合记录后，两种策略的平均排名反转", "02     独立复现", 830)
    c.label(65, 206, "单步遗憾，越低越好    /    另外 8 次训练，每次 128 个配对", 33, SUB)
    for i in range(5):
        y = 662 - 88 * i
        c.d.line((400, y, 1200, y), LINE, 2)
    for method, name, color in [("direct", "直接统计", BLUE), ("process", "过程分解", BRICK)]:
        a, b = (mean(float(r[method + "_" + col]) for r in rows) for col in ("keep", "reset"))
        y1, y2 = (662 - 3520 * (v - 0.32) for v in (a, b))
        c.d.line((400, y1, 1200, y2), color, 9)
        for x, y in [(400, y1), (1200, y2)]:
            c.mark(x, y, color, method == "process", 16)
        c.label(355, y1, f"{name}   {a:.4f}", 37, color, "rm", 1)
        c.label(1245, y2, f"{b:.4f}   {name}", 37, color, bold=1)
    for x, label in [(400, "保留组合记录"), (1200, "清空组合记录")]:
        c.label(x, 753, label, 40, INK, "mm", 1)
    c.save("reset")


def revision():
    values = sorted(float(r["direct_minus_fallback"]) for r in table("revision"))
    center = mean(values)
    half = 2.0395134464 * stdev(values) / len(values)**0.5  # t(.975, df=31)
    c = Plate("缺记录时先按 50% 估计，优势仍不确定", "03     前瞻检验", 875)
    c.label(65, 209, "每根线代表一次独立训练，按差值排列。向上表示修订组损失更低。", 33, SUB)
    for n in (-1, 0, 1):
        y = 466 - 163 * n
        c.d.line((223, y, 1520, y), SUB if n == 0 else LINE, 3)
        c.label(189, y, f"{n * .05:+.2f}" if n else "0", 32, SUB, "rm")
    for i, v in enumerate(values):
        x = 253 + 40 * i
        y = 466 - v * 3260
        c.d.rectangle((x - 12, min(y, 466), x + 12, max(y, 466)), SEA if v > 0 else BRICK)
    c.label(253, 343, "20 次修订组更好", 37, SEA, bold=1)
    c.label(1500, 595, "12 次直接统计更好", 37, BRICK, "rm", 1)
    c.d.rectangle((64, 712, 1536, 832), TINT)
    c.label(800, 770, f"平均差值 {center:+.5f} 参考轮      95% 区间  [{center-half:+.5f}, {center+half:+.5f}]",
            39, INK, "mm", 1)
    c.save("revision")


def example():
    rows = table("example")
    c = Plate("同一段经历之后，三种策略何时获得了保护？", "04     单条轨迹  /  30001 · 0 · 0", 810)
    c.label(65, 206, "每格一轮。前 22 轮共用经历，第 24 轮首次选择了不同的行动。", 33, SUB)
    palette = {"2": SEA, "1": "#D89827", "0": "#A84A32", "silent": "#C3D2D9"}
    for x, (key, label) in zip((110, 455, 855, 1260), zip(palette, ("及时保护", "同意但来迟", "发言未获助", "沉默"))):
        c.mark(x, 304, palette[key], True, 16)
        c.label(x + 35, 304, label, 34)
    for i, (key, label) in enumerate([("direct", "直接统计"), ("process", "过程分解"), ("fallback", "修订组")]):
        y = 437 + 100 * i
        c.label(65, y, label, 35, bold=1)
        events = [r for r in rows if r["method"] in ("common", key)]
        for r in events:
            x = 269 + (int(r["turn"]) - 1) * 12
            color = palette["silent" if r["action"] == "silent" else r["response"]]
            c.d.rectangle((x, y - 30, x + 9, y + 30), color)
        c.label(1525, y, f"{len(events)} 轮", 35, INK, "rm")
    for turn in (1, 24, 45, 65, 85):
        x = 274 + (turn - 1) * 12
        if turn == 24:
            c.d.rectangle((x - 10, 386, x + 10, 688), outline=INK, width=4)
        c.label(x, 730, f"第 {turn} 轮", 30, SUB, "mm")
    c.save("example")


if __name__ == "__main__":
    primary()
    reset()
    revision()
    example()
