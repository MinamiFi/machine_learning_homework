"""选做 2：记忆摘要压缩。

## 为什么是「块级」而不是「逐段」

一条记忆 = 一轮对话，实测平均 **34.7 token**（test，768 段，p50=34，p95=68）。
把 35 token 压到 30 token 是 1.17× 压缩，省下的量连一次填空输出都不够——
`docs/选做2_摘要压缩.md` §1 有完整分布。所以这里不逐段压，而是把**多个
中等分数的片段合并成一条摘要块**：6 × 35 = 210 token → 约 40 token，
5.25× 压缩，这个量级才谈得上「同预算装下更多信息」。

## 成本必须算两次

摘要本身要花 token，而且花两次：

    summary_cost = Σ(摘要 prompt 的 token + 摘要输出的 token)     # 生成时
    context_tokens                                              # 进上下文后（已含在预算里）

总成本 = context_tokens + summary_cost。只报 context_tokens 会让摘要组显得免费，
`docs/选做2_摘要压缩.md` §4 定义了「等上下文预算」与「等总成本」两个口径。

## 与主实验的一致性约束

1. `n_tokens` 一律用 `llm.count_tokens()`，不按空格估。
2. 摘要走 `ResponseCache`，key 含模型名与块内容，重跑不重复花钱。
3. 摘要块与硬过滤片段**按时间序交错**拼进上下文——不能把摘要全堆在末尾，
   否则模型读到「很久以前的事突然出现在最后」，是分布外输入。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ..common import get_logger
from .slice import segment_text
from .types import MemorySegment

log = get_logger(__name__)

__all__ = [
    "SummaryBlock",
    "block_segments",
    "build_summary_prompt",
    "summarize_bank",
    "summarize_blocks",
    "summarize_lazily",
    "interleave_by_time",
]

# 摘要 prompt。要求保留具体事实不是客套：MultiWOZ 的槽位答案全是
# 名字/价格/时间/地址/电话，摘要丢一个数字就废一个槽位。
_SUMMARY_TEMPLATE = """Summarize the following dialogue history into at most {n} words.
Keep every concrete fact: names, prices, times, dates, addresses, phone numbers, and reference codes.
Drop greetings and filler. Write plain sentences, no bullets, no preamble.

History:
{text}

Summary:"""


@dataclass
class SummaryBlock:
    """一条摘要 = 若干连续片段合并后的结果。"""

    block_id: str
    summary: str
    seg_ids: list[str]                  # 被合并的片段
    turn_range: tuple[int, int]         # (最小 turn_idx, 最大 turn_idx)，用于时间序
    max_score: float = 0.0              # 块分数 = 块内最高分
    n_source_tokens: int = 0            # 合并前这些片段的 token 总和
    summary_tokens: int = 0             # 摘要本身的 token 数
    gen_prompt_tokens: int = 0          # 生成摘要花的输入 token
    gen_new_tokens: int = 0             # 生成摘要花的输出 token
    cache_hit: bool = False

    @property
    def gen_cost(self) -> int:
        """生成这条摘要的 token 开销（不含它占用的上下文预算）。"""
        return self.gen_prompt_tokens + self.gen_new_tokens

    @property
    def compression(self) -> float:
        return self.n_source_tokens / self.summary_tokens if self.summary_tokens else 0.0

    def to_dict(self) -> dict:
        return {
            "block_id": self.block_id,
            "summary": self.summary,
            "seg_ids": list(self.seg_ids),
            "turn_range": list(self.turn_range),
            "max_score": round(float(self.max_score), 6),
            "n_source_tokens": self.n_source_tokens,
            "summary_tokens": self.summary_tokens,
            "gen_prompt_tokens": self.gen_prompt_tokens,
            "gen_new_tokens": self.gen_new_tokens,
            "gen_cost": self.gen_cost,
            "compression": round(self.compression, 3),
            "cache_hit": self.cache_hit,
        }


def block_segments(
    segs: list[MemorySegment],
    scores: np.ndarray,
    block_size: int = 6,
    exclude: set[int] | None = None,
) -> list[list[int]]:
    """把**未被选中**的片段按时间序切成连续块，块内保留原始下标。

    两个约束都是为了不浪费预算：

    1. `exclude` 里的下标（已被硬过滤选中的片段）不参与切块。否则一个块里
       5 段已选、1 段未选，摘要会把那 5 段重复写一遍——同样的信息占两次预算。
    2. 只在**连续未选段**内部切块，不跨过已选片段。跨过去的块摘要出来是
       「turn 3 + turn 200」这种拼接，模型写出来的东西既不像对话也不像事实清单。

    为什么按时间序而不是按分数聚类：时间序是唯一对 LLM 友好的顺序，
    而且主实验的上下文一直是时间序，对照组必须一致。
    """
    if block_size < 1:
        raise ValueError("block_size 必须 ≥ 1")
    exclude = exclude or set()

    # **必须先按 dialogue_id 分组**。bank 是多个对话交错拼起来的，
    # turn_idx 在每条对话里各自从 0 数起，所以「turn_idx 相邻」这个判据
    # 在跨对话处必然断开——不分组的话几乎每个块都退化成 1 段，
    # 摘要就悄悄变成了逐段摘要（实测 512 段切出 507 个块）。
    #
    # 但分组之后还有第二个问题：长历史里绝大多数干扰对话只有 1~3 段
    # （实测 512 段来自 315 个对话，173 个对话只有 1 段）。按对话分组再
    # 每 6 段切块，这些小组永远凑不满一块，块大小中位数仍是 1。
    #
    # 所以这里做**装箱**：按 dialogue_id 聚成组，再把小组依次装进
    # block_size 容量的桶里。同一对话的段不会被拆到两个桶（顺序不乱），
    # 而多个小组可以合并成一个摘要块——这正是「把零碎记忆并成一条」的本意。
    by_d: dict[str, list[int]] = {}
    for i, s in enumerate(segs):
        if i in exclude:
            continue
        by_d.setdefault(s.dialogue_id, []).append(i)

    blocks: list[list[int]] = []
    bucket: list[int] = []
    for did in sorted(by_d):
        idx = sorted(by_d[did], key=lambda i: segs[i].turn_idx)
        # 单对话超过 block_size 时先切出整块，余数进桶
        while len(idx) >= block_size:
            blocks.append(idx[:block_size])
            idx = idx[block_size:]
        if not idx:
            continue
        if len(bucket) + len(idx) > block_size:
            if bucket:
                blocks.append(bucket)
            bucket = []
        bucket.extend(idx)
        if len(bucket) >= block_size:
            blocks.append(bucket)
            bucket = []
    if bucket:
        blocks.append(bucket)
    return blocks


def build_summary_prompt(segs: list[MemorySegment], target_words: int = 30) -> str:
    """拼摘要 prompt。`target_words` 用词数而不是 token 数——
    「at most 30 tokens」模型理解不了，「at most 30 words」才是它熟悉的约束。"""
    text = "\n".join(segment_text(s) for s in segs)
    return _SUMMARY_TEMPLATE.format(n=target_words, text=text)


def _block_id(segs: list[MemorySegment], target_words: int) -> str:
    raw = "\x00".join(f"{s.seg_id}|{s.user}|{s.system}" for s in segs)
    return hashlib.sha256(f"{raw}\x00{target_words}".encode("utf-8")).hexdigest()[:16]


def summarize_blocks(
    llm,
    cache,
    segs: list[MemorySegment],
    scores: np.ndarray,
    blocks: list[list[int]],
    target_words: int = 30,
    workers: int = 1,
    max_new_tokens: int = 96,
) -> list[SummaryBlock]:
    """对给定的块逐个摘要。命中缓存的不重复生成。

    参数
    ----
    blocks : `block_segments()` 的输出，每项是一组片段下标
    target_words : 摘要的目标词数。用词不用 token，见 `build_summary_prompt`。
    """
    out: list[SummaryBlock] = []
    todo: list[tuple[int, list[MemorySegment], str, str]] = []

    for bi, idxs in enumerate(blocks):
        group = [segs[i] for i in idxs]
        bid = _block_id(group, target_words)
        prompt = build_summary_prompt(group, target_words)
        hit = cache.get(prompt, max_new_tokens) if cache else None
        if hit is not None:
            out.append(_make_block(bid, hit["text"], group, idxs, segs, scores,
                                   llm, prompt, hit, cache_hit=True))
        else:
            todo.append((bi, group, prompt, bid))

    if todo:
        log.info("摘要：缓存命中 %d，待生成 %d", len(out), len(todo))

        def _one(item):
            bi, group, prompt, bid = item
            g = llm.generate(prompt, max_new_tokens=max_new_tokens)
            if cache:
                cache.put(prompt, max_new_tokens, g.text, g.seconds,
                          kind="summary", block_id=bid)
            return bi, group, prompt, bid, g

        results = []
        if workers <= 1:
            for item in todo:
                results.append(_one(item))
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_one, it) for it in todo]
                for f in as_completed(futs):
                    results.append(f.result())

        for bi, group, prompt, bid, g in results:
            idxs = blocks[bi]
            fake_hit = {"text": g.text, "n_new_tokens": g.n_new_tokens,
                        "seconds": g.seconds}
            out.append(_make_block(bid, g.text, group, idxs, segs, scores,
                                   llm, prompt, fake_hit, cache_hit=False))

    # 按时间序返回，与上下文拼接顺序一致
    out.sort(key=lambda b: b.turn_range[0])
    return out


def _make_block(bid, text, group, idxs, segs, scores, llm, prompt, hit,
                cache_hit: bool) -> SummaryBlock:
    st = llm.count_tokens(text)
    pt = llm.count_tokens(prompt)
    return SummaryBlock(
        block_id=bid,
        summary=text.strip(),
        seg_ids=[s.seg_id for s in group],
        turn_range=(min(s.turn_idx for s in group), max(s.turn_idx for s in group)),
        max_score=float(np.max(scores[idxs])) if len(idxs) else 0.0,
        n_source_tokens=int(sum(s.n_tokens for s in group)),
        summary_tokens=st,
        gen_prompt_tokens=pt,
        gen_new_tokens=hit.get("n_new_tokens") or llm.count_tokens(text),
        cache_hit=cache_hit,
    )


def summarize_bank(
    llm,
    cache,
    segs: list[MemorySegment],
    scores: np.ndarray,
    blocks: list[list[int]],
    target_words: int = 30,
    max_new_tokens: int = 96,
    workers: int = 1,
) -> list[SummaryBlock]:
    """对给定块全部摘要（离线一次，结果进缓存，跨 query 复用）。

    这是摘要的**真实成本口径**：一次建好、多次查询。逐 query 重算摘要
    不是真实系统的做法，也会让成本随查询数线性膨胀。
    """
    return summarize_blocks(llm, cache, segs, scores, blocks,
                            target_words=target_words,
                            max_new_tokens=max_new_tokens, workers=workers)


def summarize_lazily(
    llm,
    cache,
    segs: list[MemorySegment],
    scores: np.ndarray,
    blocks: list[list[int]],
    token_budget: int,
    target_words: int = 30,
    max_new_tokens: int = 96,
    stop_margin: int = 0,
) -> list[SummaryBlock]:
    """按块分数降序，**摘要到预算装满就停**。

    为什么必须惰性：一次摘要 90 个块、只装进 3 个，摘要成本会虚高 30 倍，
    让「摘要 vs 硬过滤」的对比变成稻草人。真实系统不会这么做。

    实现上仍按块分数从高到低，但每摘要完一块就检查剩余预算；
    装不下时继续试下一块（更短的摘要可能装得下），连续 `stop_margin` 次
    装不下就停——避免为了塞一个小块把整库都摘要一遍。
    """
    ranked = sorted(range(len(blocks)), key=lambda bi: -float(np.max(scores[blocks[bi]])))
    # 上限：按「每条摘要至少 est_min_tokens」估，最多摘要这么多个块。
    # 没有这个上限时，若摘要意外地短（模型输出被截断、或 DummyLLM），
    # 会把整个库都摘要一遍——成本虚高几十倍，对比就成稻草人了。
    est_min_tokens = max(8, target_words)
    max_summarize = max(4, int(token_budget / est_min_tokens) * 2)
    kept: list[SummaryBlock] = []
    used = 0
    fails = 0
    n_done = 0
    for bi in ranked:
        if n_done >= max_summarize:
            break
        if used >= token_budget:
            break
        group = [segs[i] for i in blocks[bi]]
        bid = _block_id(group, target_words)
        prompt = build_summary_prompt(group, target_words)
        hit = cache.get(prompt, max_new_tokens) if cache else None
        if hit is not None:
            b = _make_block(bid, hit["text"], group, blocks[bi], segs, scores,
                            llm, prompt, hit, cache_hit=True)
        else:
            g = llm.generate(prompt, max_new_tokens=max_new_tokens)
            if cache:
                cache.put(prompt, max_new_tokens, g.text, g.seconds,
                          kind="summary", block_id=bid)
            b = _make_block(bid, g.text, group, blocks[bi], segs, scores,
                            llm, prompt,
                            {"text": g.text, "n_new_tokens": g.n_new_tokens},
                            cache_hit=False)
        n_done += 1
        if used + b.summary_tokens <= token_budget:
            kept.append(b)
            used += b.summary_tokens
            fails = 0
        else:
            fails += 1
            if fails > stop_margin:
                break
    kept.sort(key=lambda b: b.turn_range[0])
    return kept


def interleave_by_time(
    hard_segs: list[MemorySegment],
    blocks: list[SummaryBlock],
) -> list[tuple[int, str, str]]:
    """把硬过滤片段与摘要块按时间序交错。

    返回 `(turn_idx, kind, text)` 列表，kind ∈ {"seg", "summary"}。
    调用方（agent/loop.py）据此拼上下文。

    为什么必须交错：B2 的上下文一直是时间序的。若把摘要块全堆在末尾，
    模型读到「很久以前的事突然出现在最后」——这是分布外输入，
    对比就不公平了（差异会来自顺序而不是摘要）。
    """
    rows: list[tuple[int, str, str]] = []
    for s in hard_segs:
        rows.append((s.turn_idx, "seg", segment_text(s)))
    for b in blocks:
        # 用块的中点作为它的时间位置，避免块内多轮时顺序抖动
        mid = (b.turn_range[0] + b.turn_range[1]) // 2
        rows.append((mid, "summary", b.summary))
    rows.sort(key=lambda r: r[0])
    return rows
