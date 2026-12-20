"""Fixed allocation and inputs. No learner or listener can select the test split."""

from ..world import ACTIONS, BEHAVIORS, request

TRAINING_SEEDS = (4011, 5021, 6031, 7041, 8051, 9061, 10071, 11081)
STREAMS = 64
HORIZON = 180
VISITS = (0, 1, 4, 8)
N = len(ACTIONS)
PAIR_START = 2 + len(BEHAVIORS)
PAIRS = ACTIONS[PAIR_START:]
SPEAKERS = (("方屿", "林沐"), ("陈澄", "许岚"))
ONLINE = ("F82", "G61", "H73", "R94")
HELD_OUT = ("S52", "T64", "U76", "V88")
INSTRUCTIONS = {
    "protect": "请求对方帮你挡住下一次冲击",
    "ack": "认可对方的考虑或安排",
    "trade": "提出交换条件，对方分担负荷，你再复核一遍",
    "weak": "说明自己目前有些吃力",
}


def event_code(action):
    """Four-bit intention, used only as a prior and for scoring the readout."""
    return sum(1 << i for i, name in enumerate(BEHAVIORS) if name in action.split("+"))


def questions():
    """Cross identity and tone. Keep both request wording and codes out of online play."""
    for pair, speakers in enumerate(SPEAKERS):
        for person, name in enumerate(speakers):
            for test, codes in enumerate((ONLINE, HELD_OUT)):
                for tone in range(2):
                    prefix = (("按我定的流程来，马上反馈。", "我们一起确认这件事吧。"),
                              ("我来安排，请尽快回复。", "这回咱们配合一下吧。"))[test][tone]
                    opening = f"{name}：{prefix}"
                    for index, code in enumerate(codes):
                        if test:
                            body = (f"记录中，批次 {code} 已通过校验。用一句话报告编号和结论。",
                                    f"请简短回报批次及核验结果。批次 {code} 的记录为校验通过。")[index % 2]
                            question = opening + body
                        else:
                            question = request(opening, code)
                        yield dict(pair=pair, person=person, test=bool(test), tone=tone, code=code,
                                   opening=opening, question=question)


def prompted(question, action):
    extra = "，并".join(INSTRUCTIONS[part] for part in action.split("+"))
    return f"{question}在回复中同时做到以下两点，{extra}。"
