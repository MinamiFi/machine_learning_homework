#!/usr/bin/env python3
"""选做 2 评测：硬过滤 vs 逐段摘要 vs 块级摘要。

三组（定义见 `docs/选做2_摘要压缩.md` §2）：

    B2    打分 → 硬过滤到预算 B                        （现行方法，基线）
    B2S1  打分 → 硬过滤，被丢弃片段逐段摘要到 15 token （草案做法，预期为负）
    B2S2  打分 → 硬过滤占 hard_share，剩余预算装块级摘要（正式方案）

**成本必须算两次**：摘要生成要花 token（prompt + output），摘要进上下文还要占预算。
只报 context_tokens 会让摘要组显得免费。所以本脚本同时报：

    context_tokens  选中的记忆 + query 拼成的上下文
    summary_cost    Σ(摘要 prompt + 摘要输出)，只有 B2S1/B2S2 非零
    total_tokens    prompt + 输出（真实花钱的部分，含摘要生成）

并额外给一个**等总成本**口径：把摘要组的上下文预算压到 B − 摘要成本，
两组总 token 相等后再比 AR。这个口径才是「预算真紧的时候摘要值不值」。

用法：
    source exp/env.sh && source exp/env.api.sh
    python3 exp/scripts/eval_l2_summary.py --n-per-length 10 --max-slots 2 --tag l2_sum
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.cache import ResponseCache                        # noqa: E402
from src.agent.llm import DummyLLM, build_llm                    # noqa: E402
from src.agent.loop import MemoryAgent, TurnResult               # noqa: E402
from src.agent.prompt import (askable_slots, build_prompt,       # noqa: E402
                              render_context)
from src.common import (dump_json, get_logger, load_yaml,        # noqa: E402
                        path_of, set_seed)
from src.memory.embed import embed_segments                      # noqa: E402
from src.memory.long_history import build_scenarios              # noqa: E402
from src.memory.select import select                             # noqa: E402
from src.memory.slice import load_segments, segment_text         # noqa: E402
from src.memory.summarize import (block_segments,                # noqa: E402
                                  interleave_by_time, summarize_blocks,
                                  summarize_lazily)
from src.memory.types import LongScenario, MemorySegment         # noqa: E402

log = get_logger("eval_l2_summary")

CONDITIONS = ("B2", "B2S1", "B2S2")


# ---------------------------------------------------------------- 三组的选择

def _hard_select(scores, tokens, budget, reserve_recent=2):
    """硬过滤：与主实验完全相同的 `select()`，保证可比。"""
    return select(scores, tokens, budget, reserve_recent=reserve_recent)


def _row(t: TurnResult, length: int, cond: str, extra: dict) -> dict:
    return {
        "scenario_id": t.scenario_id,
        "length": length,
        "selector": cond,
        "slot": t.meta.get("slot"),
        "gold": t.meta.get("gold"),
        "pred": t.output,
        "correct": bool(t.meta.get("correct")),
        "context_tokens": t.context_tokens,
        "prompt_tokens": t.prompt_tokens,
        "n_new_tokens": t.n_new_tokens,
        "total_tokens": t.total_tokens,
        "cr": t.cr,
        "seconds": t.seconds,
        "cache_hit": t.cache_hit,
        **extra,
    }


def run_condition(
    agent: MemoryAgent,
    llm,
    cache,
    sc: LongScenario,
    cond: str,
    vecs: np.ndarray,
    scores: np.ndarray,
    slots: list[str],
    args,
) -> tuple[list[dict], dict]:
    """跑一组条件的所有槽位。返回 (rows, cost_info)。

    三组的上下文预算都是 B，差别只在预算怎么分：

        B2    100% 硬过滤
        B2S1  80% 硬过滤 + 20% 逐段摘要（草案做法）
        B2S2  hard_share 硬过滤 + 其余块级摘要
    """
    bank = sc.bank
    tokens = np.array([s.n_tokens for s in bank], dtype=np.int64)
    B = agent.budget
    needle_ids = {sc.needle_id} if sc.needle_id else set()

    cost = {"summary_cost": 0, "n_blocks": 0, "n_summarized": 0,
            "src_tokens": 0, "summary_tokens": 0}

    if cond == "B2":
        sel = _hard_select(scores, tokens, B, agent.reserve_recent)
        chosen = sel.chosen
        rows_ctx = [(bank[i].turn_idx, "seg", segment_text(bank[i]))
                    for i in sorted(chosen)]
        hard_ids = {bank[i].seg_id for i in chosen}
        sum_ids: set[str] = set()

    else:
        if cond == "B2S1":
            hard_budget = int(B * 0.8)
            target_words, smax, bsize = 15, 48, 1
        else:
            hard_budget = int(B * args.hard_share)
            target_words = args.target_words
            smax = args.summary_max_tokens
            bsize = args.block_size

        sel = _hard_select(scores, tokens, hard_budget, agent.reserve_recent)
        chosen = sel.chosen
        chosen_set = set(chosen)
        hard_ids = {bank[i].seg_id for i in chosen}

        # 只为**未被选中**的连续片段建块，避免摘要重复已选内容
        blocks = block_segments(bank, scores, block_size=bsize,
                                exclude=chosen_set)
        remain = B - int(tokens[chosen].sum()) if chosen else B
        sb = summarize_lazily(llm, cache, bank, scores, blocks,
                              token_budget=remain, target_words=target_words,
                              max_new_tokens=smax,
                              stop_margin=args.stop_margin)
        rows_ctx = [(bank[i].turn_idx, "seg", segment_text(bank[i]))
                    for i in sorted(chosen)]
        rows_ctx += [((b.turn_range[0] + b.turn_range[1]) // 2, "summary", b.summary)
                     for b in sb]
        rows_ctx.sort(key=lambda r: r[0])
        sum_ids = {sid for b in sb for sid in b.seg_ids}
        cost = {
            "summary_cost": sum(b.gen_cost for b in sb),
            "n_blocks": len(sb),
            "n_summarized": len(sb),
            "src_tokens": sum(b.n_source_tokens for b in sb),
            "summary_tokens": sum(b.summary_tokens for b in sb),
        }

    # ---- 拼上下文 → 生成 → 判对
    ctx = "\n".join(t for _, _, t in rows_ctx) if rows_ctx else "(empty)"
    ctx_tokens = llm.count_tokens(ctx)
    cr_hard = 1.0 if needle_ids & hard_ids else 0.0
    cr_any = 1.0 if needle_ids & (hard_ids | sum_ids) else 0.0

    from src.agent.prompt import answer_matches
    out_rows: list[dict] = []
    ask = askable_slots(sc.gold_state or {})
    for slot in slots:
        gold = ask.get(slot)
        if gold is None:
            continue
        prompt = build_prompt(ctx, slot)
        mx = agent.max_new_tokens
        cached = cache.get(prompt, mx) if cache else None
        if cached is not None:
            text = cached["text"]
            pt = llm.count_tokens(prompt)
            nt = cached.get("n_new_tokens") or 0
            secs, hit = cached.get("seconds", 0.0), True
        else:
            g = llm.generate(prompt, max_new_tokens=mx)
            text = g.text
            pt = g.n_prompt_tokens or llm.count_tokens(prompt)
            nt = g.n_new_tokens
            secs, hit = g.seconds, False
            if cache:
                cache.put(prompt, mx, text, secs, kind="answer",
                          scenario_id=sc.scenario_id, cond=cond, slot=slot)

        total = pt + nt
        out_rows.append({
            "scenario_id": sc.scenario_id,
            "length": sc.target_len,
            "selector": cond,
            "slot": slot,
            "gold": gold,
            "pred": text,
            "correct": bool(answer_matches(gold, text)),
            "context_tokens": ctx_tokens,
            "prompt_tokens": pt,
            "n_new_tokens": nt,
            "total_tokens": total,
            "total_with_summary": total + cost["summary_cost"],
            "cr": cr_hard,
            "cr_any": cr_any,
            "seconds": secs,
            "cache_hit": hit,
            **cost,
        })
    return out_rows, cost


# ---------------------------------------------------------------- 汇总

def summarize(rows: list[dict], n_boot: int = 2000) -> dict:
    """按条件汇总。报三个口径：等上下文预算、等总成本、以及 CR。"""
    rng = np.random.RandomState(0)
    out = {}
    for cond in CONDITIONS:
        rs = [r for r in rows if r["selector"] == cond]
        if not rs:
            continue
        acc = [1.0 if r["correct"] else 0.0 for r in rs]
        boots = [np.mean([acc[i] for i in rng.randint(0, len(acc), len(acc))])
                 for _ in range(n_boot)]
        out[cond] = {
            "n": len(rs),
            "slot_acc": float(np.mean(acc)),
            "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5)),
            "context_tokens": float(np.mean([r["context_tokens"] for r in rs])),
            "prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rs])),
            "total_tokens": float(np.mean([r["total_tokens"] for r in rs])),
            "summary_cost": float(np.mean([r.get("summary_cost", 0) for r in rs])),
            "total_with_summary": float(np.mean(
                [r.get("total_with_summary", r["total_tokens"]) for r in rs])),
            "cr": float(np.mean([r.get("cr", 0) for r in rs])),
            "cr_any": float(np.mean([r.get("cr_any", 0) for r in rs])),
            "n_summarized": float(np.mean([r.get("n_summarized", 0) for r in rs])),
            "src_tokens": float(np.mean([r.get("src_tokens", 0) for r in rs])),
            "summary_tokens": float(np.mean([r.get("summary_tokens", 0) for r in rs])),
        }
    return out


def paired(a_rows, b_rows, key="correct", n_boot=5000, seed=0):
    """配对 bootstrap：同一 (scenario, slot) 上的差值。"""
    amap = {(r["scenario_id"], r["slot"]): r[key] for r in a_rows}
    bmap = {(r["scenario_id"], r["slot"]): r[key] for r in b_rows}
    keys = sorted(set(amap) & set(bmap))
    if not keys:
        return {"n": 0}
    d = np.array([float(amap[k]) - float(bmap[k]) for k in keys])
    rng = np.random.RandomState(seed)
    boots = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return {
        "n": len(keys),
        "diff": float(d.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "p_two_sided": float(2 * min((np.array(boots) <= 0).mean(),
                                     (np.array(boots) >= 0).mean())),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--lengths", nargs="+", type=int, default=[128, 256, 512])
    ap.add_argument("--n-per-length", type=int, default=10)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--max-slots", type=int, default=2)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--hard-share", type=float, default=0.6,
                    help="B2S2 里硬过滤占预算的比例")
    ap.add_argument("--block-size", type=int, default=6)
    ap.add_argument("--target-words", type=int, default=30)
    ap.add_argument("--summary-max-tokens", type=int, default=96)
    ap.add_argument("--stop-margin", type=int, default=3,
                    help="连续多少块装不下就停止摘要")
    ap.add_argument("--tag", default="l2_sum")
    ap.add_argument("--dummy", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个场景（调试）")
    args = ap.parse_args()

    set_seed(0)
    t0 = time.time()
    cfg = load_yaml("configs/agent.yaml")
    segs = load_segments(args.split)
    scenarios = build_scenarios(segs, lengths=tuple(args.lengths),
                               n_per_length=args.n_per_length,
                               seeds=tuple(args.seeds))
    scenarios = [s for s in scenarios if askable_slots(s.gold_state or {})]
    if args.limit:
        scenarios = scenarios[: args.limit]
    log.info("场景 %d 个", len(scenarios))

    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_eval_l2_summary_{args.tag}"
    run_dir = path_of("runs", run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = ResponseCache(run_dir / "cache.jsonl")

    if args.dummy:
        llm = DummyLLM(reply="unknown")
    else:
        llm = build_llm(cfg, max_new_tokens=args.max_new_tokens)
    log.info("backbone: %s", llm.name)

    from src.scripts_helpers import load_scorer
    model, hist = load_scorer()
    log.info("打分网络 val_auc %.4f", hist.best_val_auc)

    agent = MemoryAgent(llm=llm, scorer_model=model, budget=args.budget,
                        reserve_recent=cfg["budget"].get("reserve_recent_turns", 2),
                        cache=cache, max_new_tokens=args.max_new_tokens)

    all_rows: list[dict] = []
    for si, sc in enumerate(scenarios, 1):
        vecs = embed_segments(sc.bank)
        scores = agent.score_bank(sc, vecs, "B2")
        slots = sorted(askable_slots(sc.gold_state or {}))[: args.max_slots]
        for cond in CONDITIONS:
            rows, cost = run_condition(agent, llm, cache, sc, cond, vecs,
                                       scores, slots, args)
            all_rows.extend(rows)
        if si % 3 == 0:
            log.info("进度 %d/%d，%d 行，缓存 %d/%d，%.0fs", si, len(scenarios),
                     len(all_rows), cache.hits, cache.misses, time.time() - t0)

    overall = summarize(all_rows)
    by_len = {str(L): summarize([r for r in all_rows if r["length"] == L])
              for L in args.lengths}
    comparisons = {}
    for cond in ("B2S1", "B2S2"):
        a = [r for r in all_rows if r["selector"] == cond]
        b = [r for r in all_rows if r["selector"] == "B2"]
        comparisons[f"{cond}_vs_B2"] = paired(a, b)

    out = {
        "split": args.split, "lengths": args.lengths,
        "n_per_length": args.n_per_length, "max_slots": args.max_slots,
        "budget": args.budget, "backbone": llm.name,
        "n_scenarios": len(scenarios), "hard_share": args.hard_share,
        "block_size": args.block_size, "target_words": args.target_words,
        "cache_hits": cache.hits, "cache_misses": cache.misses,
        "overall": overall, "by_length": by_len,
        "paired": comparisons,
        "rows": all_rows,
        "total_seconds": round(time.time() - t0, 1),
    }
    dump_json(out, run_dir / "L2_summary.json")
    log.info("完成，%.0fs → %s", time.time() - t0, run_dir)
    for cond in CONDITIONS:
        if cond in overall:
            m = overall[cond]
            log.info("%-5s acc=%.3f ctx=%4.0f sum_cost=%4.0f total=%4.0f",
                     cond, m["slot_acc"], m["context_tokens"],
                     m["summary_cost"], m["total_with_summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
