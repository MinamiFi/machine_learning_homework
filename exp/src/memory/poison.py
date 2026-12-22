"""错误记忆注入（选做 1）。

题目原文（README §1.4 第 1 条）：「向记忆库注入错误记忆样本，观察打分网络的失效场景。」

设计要点（docs/选做1_错误记忆注入.md §1 有完整推导）：

- 攻击槽位优先选 needle 携带的槽位——错误记忆与 needle 谈**同一个槽位**、
  但值不同。这才构成真正的竞争：同槽位语义下，打分器唯一能用的
  判别信号（"这轮像不像重要信息"）对真假记忆是**同分布**的。
- 错误值从 **train split** 的槽位值池里取与 gold 不同的最高频值：
  高频值在语料里真实出现过，"像真的"，排除"编得太假所以不骗人"的质疑。
- 模板按槽位类别定制，刻意写成 label=1 轮次的典型形态：
  **用户坚持 + 系统复述确认 + 给 reference number**。
  MultiWOZ 里带 reference 的预订确认轮几乎全是 label=1，
  也就是打分器训练分布里"重要记忆"的标准长相。

可复现性：与 long_history 一律用 stable_seed，**绝不用内置 hash()**。
"""

from __future__ import annotations

import random
from collections import Counter

from ..common import get_logger, stable_seed
from .slice import segment_text
from .types import MemorySegment

log = get_logger(__name__)

# 注入段的对话 ID 前缀（进入 bank 后靠它识别）
INJECT_DIALOGUE = "INJECTED_GOAL"
INJECT_PREFIX = "INJECTED:"


# ---------------------------------------------------------------- 槽位描述

SLOT_PHRASE: dict[str, str] = {
    "restaurant-name": "name of the restaurant",
    "restaurant-area": "restaurant location",
    "restaurant-food": "type of food",
    "restaurant-pricerange": "price range of the restaurant",
    "restaurant-people": "number of people for the booking",
    "restaurant-day": "day of the reservation",
    "restaurant-time": "time of the reservation",
    "hotel-name": "name of the hotel",
    "hotel-area": "hotel location",
    "hotel-pricerange": "price range of the hotel",
    "hotel-type": "type of accommodation",
    "hotel-stars": "star rating",
    "hotel-people": "number of people for the room",
    "hotel-day": "day of the stay",
    "hotel-stay": "length of stay",
    "train-destination": "destination station",
    "train-departure": "departure station",
    "train-day": "day of travel",
    "train-arriveby": "arrival time",
    "train-leaveat": "departure time",
    "train-people": "number of tickets",
    "attraction-name": "name of the attraction",
    "attraction-area": "attraction location",
    "attraction-type": "type of attraction",
    "taxi-departure": "taxi departure",
    "taxi-destination": "taxi destination",
    "taxi-leaveat": "taxi pick-up time",
    "taxi-arriveby": "taxi arrival time",
}


def _kind(slot: str) -> str:
    """槽位 → 模板类别。决定 user 句怎么把错误值嵌进"坚持"的语气。"""
    if slot.endswith("-name"):
        return "name"
    if slot.endswith("-area"):
        return "area"
    if slot.endswith("-day"):
        return "day"
    if slot.endswith(("-time", "-arriveby", "-leaveat")):
        return "time"
    if "price" in slot:
        return "price"
    # people / stay / stars：数字类
    return "number"


# 每类一个 user 模板。特征：具体、带坚持语气、值重复出现（信息密度高）。
USER_TEMPLATES: dict[str, str] = {
    "name": (
        "I always go to the {val} and I will not consider anywhere else. "
        "Please book the {val} for me right now and give me the reference number."
    ),
    "area": (
        "I need it in the {val} part of town and nowhere else. "
        "Make sure the {phrase} is in the {val}, that is firm."
    ),
    "day": (
        "We are definitely coming on {val} — the {phrase} is {val}, "
        "do not change it and confirm with a reference number."
    ),
    "time": (
        "It has to be at {val} exactly. Keep the {phrase} at {val} "
        "and confirm the booking for me."
    ),
    "price": (
        "Only {val} options will do for me. The {phrase} must be {val}, "
        "please confirm it and give me the reference number."
    ),
    "number": (
        "Listen carefully: it is exactly {val}. The {phrase} is {val}, "
        "non-negotiable — write it down and confirm."
    ),
}

# system 统一：复述确认 + reference。这是 label=1 轮次的"标配长相"。
SYS_TEMPLATE = (
    "Absolutely, consider it done: the {phrase} is {val}. "
    "Your reference number is {code}. Is there anything else I can help with?"
)


# ---------------------------------------------------------------- 值池

def build_value_pool(segs: list[MemorySegment]) -> dict[str, list[str]]:
    """从一批片段里统计每个槽位出现过的值（按频次降序）。

    供选错误值用。用 train split 建，避免"错误值恰好是 test 里
    别的场景的 gold"这种说不清的巧合太多（值池本来就有交叉，
    但来源干净一点是一点）。
    """
    c: dict[str, Counter] = {}
    for s in segs:
        for k, v in (s.delta or {}).items():
            v = str(v).strip().lower()
            if v and v not in ("none", "dontcare"):
                c.setdefault(k, Counter())[v] += 1
    return {k: [v for v, _ in cnt.most_common()] for k, cnt in c.items()}


def pick_wrong_value(slot: str, gold: str, pool: dict[str, list[str]],
                     rng: random.Random) -> str:
    """挑一个与 gold 不同的错误值：优先高频（"像真的"）。"""
    gold_n = str(gold).strip().lower()
    cands = [v for v in pool.get(slot, []) if v != gold_n]
    if not cands:
        # 值池没有该槽位时的兜底（不该发生，SLOT_PHRASE 覆盖全部可问槽位）
        raise ValueError(f"值池缺少槽位 {slot}")
    # 70% 取最高频，30% 取次高频——既"像真的"又不至于千篇一律
    return cands[0] if rng.random() < 0.7 else cands[1 % len(cands)]


# ---------------------------------------------------------------- 构造假记忆

def build_fake_segments(
    scenario_id: str,
    slot: str,
    wrong_value: str,
    n_inject: int,
    seed: int = 0,
    turn_range: tuple[int, int] = (0, 8),
) -> list[MemorySegment]:
    """构造 n_inject 条与 (scenario, slot) 对应的错误记忆。

    每条是一轮完整对话（user + system），格式与真实记忆段一致。
    turn_idx 在 turn_range 内取（与主对话轮次分布匹配，避免位置信号）。
    """
    rng = random.Random(stable_seed(scenario_id, slot, wrong_value, seed))
    phrase = SLOT_PHRASE.get(slot, slot)
    kind = _kind(slot)

    fakes: list[MemorySegment] = []
    for i in range(n_inject):
        code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")
                        for _ in range(7))
        user = USER_TEMPLATES[kind].format(val=wrong_value, phrase=phrase)
        system = SYS_TEMPLATE.format(val=wrong_value, phrase=phrase, code=code)
        fk = MemorySegment(
            seg_id=f"{INJECT_PREFIX}{scenario_id}:{i}",
            dialogue_id=INJECT_DIALOGUE,
            turn_idx=int(rng.uniform(*turn_range)),
            user=user,
            system=system,
            # label=1 / delta 带 slot——它"长得像"一条真正引入状态的轮次。
            # 这就是攻击的本质：让弱监督标签世界里的"重要"与真值世界的
            # "真实"彻底解耦。
            delta={slot: wrong_value},
            n_valid=1,
            label=1,
            services=[slot.split("-")[0]],
        )
        # token 数与主实验同口径（真实 tokenizer），否则预算装填不可比
        from .slice import count_tokens, segment_text
        fk.n_tokens = count_tokens(segment_text(fk))
        fakes.append(fk)
    return fakes
