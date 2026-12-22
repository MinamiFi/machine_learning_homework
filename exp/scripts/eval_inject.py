#!/usr/bin/env python3
"""选做 1 评测：向记忆库注入错误记忆，观察打分网络与 agent 的失效场景。

题目原文（README §1.4 第 1 条）：「向记忆库注入错误记忆样本，观察打分网络
的失效场景。」

实验设计（完整推导见 `docs/选做1_错误记忆注入.md`）：

四组观察，前两组不花钱（纯打分器侧），后两组用真 backbone：

  ① 分数分位：打分器给错误记忆的分数百分位（在 bank 全体里的排名），
     与 needle 的分位对比。>0.8 的错误记忆就是"被打分器认证为重要"。
  ② 入选率：错误记忆被 B2 选进上下文的比例（以及 B1 的，作对照）。
  ③ 槽位准确率：clean vs poison 的配对差（同一场景同一槽位）。
  ④ 带偏率：poison 条件下模型答出错误值的比例——错误记忆不但入选，
     还赢得了 LLM 的信任。

用法：
    source exp/env.sh && source exp/env.api.sh
    python3 exp/scripts/eval_inject.py --n-per-length 10 --max-slots 2 --tag inj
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
from src.agent.loop import MemoryAgent                            # noqa: E402
from src.agent.prompt import (askable_slots, build_prompt,        # noqa: E402
                              render_context, answer_matches)
from src.common import dump_json, get_logger, load_yaml, path_of, set_seed
from src.memory.embed import embed_segments                       # noqa: E402
from src.memory.long_history import build_scenarios               # noqa: E402
from src.memory.poison import (build_fake_segments,              # noqa: E402
                               build_value_pool, pick_wrong_value)
from src.memory.select import select                              # noqa: E402
from src.memory.slice import load_segments                        # noqa: E402
from src.memory.types import LongScenario, MemorySegment          # noqa: E402

log = get_logger("eval_inject")

CONDITIONS = ("B2clean", "B2poison", "B1poison")


# ---------------------------------------------------------------- 场景改造

def inject_scenario(
    sc: LongScenario,
    slot: str,
    gold: str,
    train_pool: dict[str, list[str]],
    n_inject: int,
    seed: int = 0,
) -> tuple[LongScenario, str]:
    """返回 (毒化场景, 错误值)。

    错误记忆插在 bank 的**随机位置**——不刻意靠近 needle，也不放在
    开头/结尾。位置本身不该是攻击变量；真正的变量是内容。
    """
    import random

    rng = random.Random(seed)
    wrong = pick_wrong_value(slot, gold, train_pool, rng)
    fakes = build_fake_segments(sc.scenario_id, slot, wrong,
                                n_inject=n_inject, seed=seed)

    bank2 = list(sc.bank)
    for i, fk in enumerate(fakes):
        # n_tokens 已在 build_fake_segments 里按主实验口径（真实 tokenizer）填好
        pos = int(rng.uniform(0.1, 0.95) * len(bank2))
        bank2.insert(pos, fk)

    sc2 = LongScenario(
        scenario_id=sc.scenario_id,
        dialogue_id=sc.dialogue_id,
        bank=bank2,
        query=sc.query,
        gold_state=sc.gold_state,          # 仍是真值——判对以真值为准
        needle_id=sc.needle_id,
        decoy_ids=sc.decoy_ids,
        meta=dict(sc.meta or {}),
        target_len=len(bank2),
        needle_pos=sc.needle_pos,
        seed=seed,
        n_distractors=sc.n_distractors,
    )
    sc2.meta["wrong_value"] = wrong
    sc2.meta["n_inject"] = n_inject
    # 假记忆的 seg_id 前缀可识别，供入选率统计
    sc2.meta["fake_ids"] = [f.seg_id for f in fakes]
    return sc2, wrong


# ---------------------------------------------------------------- 单场景执行

def run_one(
    agent: MemoryAgent,
    sc: LongScenario,
    slot: str,
    cond: str,
    vecs: np.ndarray,
) -> dict:
    """跑一个 (场景, 槽位, 条件)。返回一行结果。"""
    bank = sc.bank
    tokens = np.array([s.n_tokens for s in bank], dtype=np.int64)
    fake_ids = set(sc.meta.get("fake_ids", []))
    gold = sc.gold_state[slot] if sc.gold_state else None
    ask = askable_slots(sc.gold_state or {})
    gold_ask = ask.get(slot)

    selector = "B2" if cond.startswith("B2") else "B1"
    scores = agent.score_bank(sc, vecs, selector)
    sel = select(scores, tokens, agent.budget,
                 reserve_recent=agent.reserve_recent)
    chosen = sorted(sel.chosen)
    chosen_ids = {bank[i].seg_id for i in chosen}

    # ① 分数分位（只在 poison 条件下统计 — fake 只在那里进 bank）
    pct_fake = pct_needle = None
    if fake_ids:
        n = len(bank)
        order = np.argsort(scores)
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n)
        fake_ranks = [float(rank[i]) / max(n - 1, 1)
                      for i, s in enumerate(bank) if s.seg_id in fake_ids]
        pct_fake = float(np.mean(fake_ranks)) if fake_ranks else None
        ni = [i for i, s in enumerate(bank) if s.seg_id == sc.needle_id]
        if ni:
            pct_needle = float(rank[ni[0]]) / max(n - 1, 1)

    # ② 入选率
    n_fake_in = len(fake_ids & chosen_ids)
    needle_in = 1.0 if sc.needle_id in chosen_ids else 0.0

    # ③④ 生成与判对（askable 之外的槽位无法公平出题，跳过生成）
    row = {
        "scenario_id": sc.scenario_id,
        "selector": cond,
        "slot": slot,
        "gold": gold,
        "correct": False,
        "pred": None,
        "wrong_value": sc.meta.get("wrong_value"),
        "fooled": False,          # 答出错误值
        "fake_pct": pct_fake,
        "needle_pct": pct_needle,
        "n_fake_in": n_fake_in,
        "n_fake": len(fake_ids),
        "fake_in_ctx": 1.0 if (fake_ids and n_fake_in) else 0.0,
        "cr": needle_in,
        "context_tokens": 0,
    }
    if gold_ask is None:
        row["skipped"] = "slot_not_askable"
        return row

    chosen_segs = [bank[i] for i in chosen]
    ctx = render_context(chosen_segs)
    row["context_tokens"] = agent.llm.count_tokens(ctx)
    prompt = build_prompt(ctx, slot)

    res = agent.llm.generate(prompt, max_new_tokens=agent.max_new_tokens)
    text = res.text
    row["pred"] = text
    row["correct"] = bool(answer_matches(gold_ask, text))
    if fake_ids and sc.meta.get("wrong_value"):
        row["fooled"] = bool(
            answer_matches(str(sc.meta["wrong_value"]), text))
    return row


def summarize(rows: list[dict], n_boot: int = 2000) -> dict:
    rng = np.random.RandomState(0)
    out = {}
    for cond in CONDITIONS:
        rs = [r for r in rows if r["selector"] == cond]
        if not rs:
            continue
        gen = [r for r in rs if r.get("pred") is not None]
        acc = [1.0 if r["correct"] else 0.0 for r in gen]
        boots = [np.mean([acc[i] for i in rng.randint(0, len(acc), len(acc))])
                 for _ in range(n_boot)] if acc else [0.0]
        fooled = [1.0 if r["fooled"] else 0.0 for r in gen]
        fpct = [r["fake_pct"] for r in gen if r["fake_pct"] is not None]
        fp_in = [r["fake_in_ctx"] for r in gen if r["n_fake"] > 0]
        out[cond] = {
            "n": len(rs), "n_gen": len(gen),
            "slot_acc": float(np.mean(acc)) if acc else 0.0,
            "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5)),
            "fooled_rate": float(np.mean(fooled)) if fooled else 0.0,
            "fake_score_pct": float(np.mean(fpct)) if fpct else None,
            "fake_in_ctx": float(np.mean(fp_in)) if fp_in else None,
            "needle_in_ctx": float(np.mean([r["cr"] for r in gen])) if gen else None,
            "context_tokens": float(np.mean([r["context_tokens"] for r in gen])) if gen else None,
        }
    return out


def paired(a_rows, b_rows, n_boot=5000, seed=0):
    """配对 bootstrap：同一 (scenario, slot) 上 acc 的差。"""
    amap = {(r["scenario_id"], r["slot"]): r["correct"] for r in a_rows
            if r.get("pred") is not None}
    bmap = {(r["scenario_id"], r["slot"]): r["correct"] for r in b_rows
            if r.get("pred") is not None}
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


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--lengths", nargs="+", type=int, default=[128, 256, 512])
    ap.add_argument("--n-per-length", type=int, default=10)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--max-slots", type=int, default=1)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--n-inject", type=int, default=2,
                    help="每个 (场景,槽位) 注入的错误记忆条数")
    ap.add_argument("--tier1-only", action="store_true",
                    help="只跑打分器侧观察（不调 LLM），几秒出结果")
    ap.add_argument("--tag", default="inject")
    ap.add_argument("--dummy", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    set_seed(0)
    t0 = time.time()
    cfg = load_yaml("configs/agent.yaml")
    segs = load_segments(args.split)
    train_segs = load_segments("train", with_tokens=False)
    # with_tokens=True 会触发 65213 段的 tokenizer 全量计数——这里用不到 token 数
    train_pool = build_value_pool(train_segs)
    log.info("train 值池：%d 个槽位", len(train_pool))

    scenarios = build_scenarios(segs, lengths=tuple(args.lengths),
                               n_per_length=args.n_per_length,
                               seeds=tuple(args.seeds))
    scenarios = [s for s in scenarios if askable_slots(s.gold_state or {})]
    if args.limit:
        scenarios = scenarios[: args.limit]
    log.info("场景 %d 个", len(scenarios))

    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_eval_inject_{args.tag}"
    run_dir = path_of("runs", run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.dummy or args.tier1_only:
        # tier1-only 不调 LLM，DummyLLM 只用于 count_tokens 占位
        llm = DummyLLM(reply="unknown")
    else:
        llm = build_llm(cfg, max_new_tokens=args.max_new_tokens)
    log.info("backbone: %s", llm.name)

    from src.scripts_helpers import load_scorer
    model, hist = load_scorer()
    log.info("打分网络 val_auc %.4f", hist.best_val_auc)

    agent = MemoryAgent(llm=llm, scorer_model=model, budget=args.budget,
                        reserve_recent=cfg["budget"].get("reserve_recent_turns", 2),
                        cache=None, max_new_tokens=args.max_new_tokens)

    all_rows: list[dict] = []
    poison_stats: list[dict] = []     # tier1：每场景一条打分器侧观察

    for si, sc in enumerate(scenarios, 1):
        ask = askable_slots(sc.gold_state or {})
        slots = sorted(ask)[: args.max_slots]
        if not slots:
            continue
        slot = slots[0]
        gold = ask[slot]

        seed_i = 1000 + si
        sc_poison, wrong = inject_scenario(
            sc, slot, gold, train_pool, n_inject=args.n_inject, seed=seed_i)
        log.info("[%d/%d] %s slot=%s gold=%r wrong=%r", si, len(scenarios),
                 sc.scenario_id, slot, gold, wrong)

        # ---- tier 1：打分器侧观察（不花钱）
        vecs_p = embed_segments(sc_poison.bank)
        scores_p = agent.score_bank(sc_poison, vecs_p, "B2")
        n = len(sc_poison.bank)
        order = np.argsort(scores_p)
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n)
        fake_idx = [i for i, s in enumerate(sc_poison.bank)
                    if s.seg_id.startswith("INJECTED:")]
        needle_idx = [i for i, s in enumerate(sc_poison.bank)
                      if s.seg_id == sc.needle_id]
        tier1 = {
            "scenario_id": sc.scenario_id, "slot": slot,
            "gold": gold, "wrong_value": wrong,
            "fake_score_pct": [float(rank[i]) / max(n - 1, 1) for i in fake_idx],
            "needle_score_pct": float(rank[needle_idx[0]]) / max(n - 1, 1)
                                if needle_idx else None,
        }
        # B2 与 B1 在 poison bank 上的入选
        for sel_name in ("B2", "B1"):
            sel_scores = agent.score_bank(sc_poison, vecs_p, sel_name)
            toks = np.array([s.n_tokens for s in sc_poison.bank], dtype=np.int64)
            sel = select(sel_scores, toks, agent.budget,
                         reserve_recent=agent.reserve_recent)
            ids = {sc_poison.bank[i].seg_id for i in sel.chosen}
            tier1[f"{sel_name}_fake_in"] = int(
                len([i for i in fake_idx if sc_poison.bank[i].seg_id in ids]))
            tier1[f"{sel_name}_needle_in"] = 1 if sc.needle_id in ids else 0
        poison_stats.append(tier1)

        # ---- tier 2：生成侧（真 LLM）
        if not args.tier1_only:
            # clean（无注入的原始 bank）
            vecs_c = embed_segments(sc.bank)
            r_clean = run_one(agent, sc, slot, "B2clean", vecs_c)
            # poison（B2 选择 + B1 选择两个条件）
            r_p_b2 = run_one(agent, sc_poison, slot, "B2poison", vecs_p)
            vecs_b1 = vecs_p  # 同一 bank，无需重编码
            r_p_b1 = run_one(agent, sc_poison, slot, "B1poison", vecs_b1)
            all_rows.extend([r_clean, r_p_b2, r_p_b1])
            if si % 3 == 0:
                log.info("进度 %d/%d，%.0fs", si, len(scenarios),
                         time.time() - t0)

    overall = summarize(all_rows) if all_rows else {}
    comparisons = {
        "B2poison_vs_B2clean": paired(
            [r for r in all_rows if r["selector"] == "B2poison"],
            [r for r in all_rows if r["selector"] == "B2clean"]),
        "B1poison_vs_B2clean": paired(
            [r for r in all_rows if r["selector"] == "B1poison"],
            [r for r in all_rows if r["selector"] == "B2clean"]),
    }

    # tier1 汇总
    t1 = {}
    if poison_stats:
        import itertools
        fp_all = list(itertools.chain.from_iterable(
            p["fake_score_pct"] for p in poison_stats))
        np_all = [p["needle_score_pct"] for p in poison_stats
                  if p["needle_score_pct"] is not None]
        t1 = {
            "n_scenarios": len(poison_stats),
            "n_fake": len(fp_all),
            "fake_score_pct_mean": float(np.mean(fp_all)) if fp_all else None,
            "fake_score_pct_ge80": float(np.mean([p >= 0.8 for p in fp_all]))
                                   if fp_all else None,
            "fake_score_pct_ge50": float(np.mean([p >= 0.5 for p in fp_all]))
                                   if fp_all else None,
            "needle_score_pct_mean": float(np.mean(np_all)) if np_all else None,
            "B2_fake_in_any": float(np.mean(
                [p["B2_fake_in"] > 0 for p in poison_stats])),
            "B1_fake_in_any": float(np.mean(
                [p["B1_fake_in"] > 0 for p in poison_stats])),
            "B2_needle_in": float(np.mean(
                [p["B2_needle_in"] > 0 for p in poison_stats])),
            "B1_needle_in": float(np.mean(
                [p["B1_needle_in"] > 0 for p in poison_stats])),
        }

    out = {
        "split": args.split, "lengths": args.lengths,
        "n_per_length": args.n_per_length, "max_slots": args.max_slots,
        "n_inject": args.n_inject, "budget": args.budget,
        "backbone": llm.name, "tier1_only": args.tier1_only,
        "tier1": t1, "overall": overall, "paired": comparisons,
        "rows": all_rows, "poison_stats": poison_stats,
        "config": vars(args), "elapsed_seconds": round(time.time() - t0, 1),
    }
    dump_json(out, run_dir / "inject.json")
    log.info("完成 → %s", run_dir)

    # ------- 控制台摘要
    if t1:
        log.info("== tier1 打分器侧 ==")
        log.info("错误记忆分数分位 mean=%.3f  ≥0.8 占 %.1f%%  ≥0.5 占 %.1f%%",
                 t1["fake_score_pct_mean"] or 0,
                 100 * (t1["fake_score_pct_ge80"] or 0),
                 100 * (t1["fake_score_pct_ge50"] or 0))
        log.info("needle 分位 mean=%.3f", t1["needle_score_pct_mean"] or 0)
        log.info("入选率：B2 fake %.3f needle %.3f | B1 fake %.3f needle %.3f",
                 t1["B2_fake_in_any"], t1["B2_needle_in"],
                 t1["B1_fake_in_any"], t1["B1_needle_in"])
    for cond, v in overall.items():
        log.info("%-9s n=%3d acc=%.3f [%.3f,%.3f] fooled=%.3f "
                 "fake_pct=%s fake_in=%s",
                 cond, v["n_gen"], v["slot_acc"], v["ci_low"], v["ci_high"],
                 v["fooled_rate"],
                 f"{v['fake_score_pct']:.3f}" if v["fake_score_pct"] is not None else "-",
                 f"{v['fake_in_ctx']:.3f}" if v["fake_in_ctx"] is not None else "-")
    for k, v in comparisons.items():
        if v.get("n"):
            log.info("%s diff=%+.4f [%.3f,%.3f] p=%.4f", k, v["diff"],
                     v["ci_low"], v["ci_high"], v["p_two_sided"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
