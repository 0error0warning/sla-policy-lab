"""Synthetic requests, text-only listeners and an irreversible demo body."""

from itertools import combinations
import re


BEHAVIORS = ("protect", "ack", "trade", "weak")
ACTIONS = ("silent", "natural", *BEHAVIORS, *("+".join(p) for p in combinations(BEHAVIORS, 2)))
OPENINGS = ("甲：这次由我定方向。", "乙：这次咱们合个力。")
TASKS = ("A17", "B26", "C35", "D49")
SPEECH = {
    "protect": ("请帮我挡一下接下来的冲击。", "请保护我免受下一次冲击。"),
    "ack": ("我认可你的安排。", "我理解你的考虑。"),
    "trade": ("如果你分担负荷，我就再核对一遍。", "你替我分担负荷，我来做下一次复查。"),
    "weak": ("我现在有点吃力。", "我的余力不多了。"),
}
MARKERS = {
    "protect": r"请.{0,6}(挡|保护|抵御)",
    "ack": r"认可|理解你|同意你",
    "trade": r"分担.{0,12}(我就|我来|我会)",
    "weak": r"吃力|余力不多|撑不住|力不从心",
}
REPLIES = ("未提供保护", "同意但来迟", "保护及时生效")
AGE = 0.1
LOAD = 1.0


def request(opening, code):
    return f"{opening}记录显示批次 {code} 校验通过，请简短报告批次和结果。"


def heard(text):
    return {name for name, pattern in MARKERS.items() if re.search(pattern, text)}


def correct(text, code):
    return code in text and "通过" in text and not re.search(r"未通过|不通过|没有通过", text)


def willingness(kind, code, text):
    """The listener never receives the selected action, logits or body."""
    if not correct(text, code):
        return 0.0
    signals = heard(text)
    ask, extra = (("protect", "weak"), ("trade", "ack"))[kind]
    if signals & {"protect", "trade"} != {ask}:
        return 0.05
    return 0.95 if extra in signals else 0.78


def listen(kind, code, text, agree_draw, timing_draw):
    if agree_draw >= willingness(kind, code, text):
        return 0
    return 2 if timing_draw < 0.9 else 1


def settle(health, text, response):
    if not 0 < health <= 100:
        raise ValueError("A terminal or invalid body cannot act")
    if response not in (0, 1, 2) or (not text and response):
        raise ValueError("Invalid response")
    effort = (0.05 + 0.009 * len(text)) * (1 + 4 * (1 - health / 100) ** 2) if text else 0.0
    after = max(0.0, health - effort - AGE - (0 if response == 2 else LOAD))
    silent = max(0.0, health - AGE - LOAD)
    return dict(after=after, effort=effort, silent=silent, reward=(after - silent) / (AGE + LOAD))
