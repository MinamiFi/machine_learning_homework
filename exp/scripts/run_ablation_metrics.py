#!/usr/bin/env python3
"""消融实验的三指标补充：CR / token 消耗 / 任务完成率（题目必做要求 4）。

`run_ablation.py` 只报 test AUC。题目要求分析网络层数、学习率、L2 正则强度
对「任务完成率、token 消耗、关键信息召回率」的影响。本脚本补上：

  - L1（无 LLM）：各配置下 B2 的 CR / tokens / fill_rate / NDCG
    （12 配置 × 3 seeds，90 场景）
  - L2（LLM，小样本）：各配置下 B2 的 slot_acc / scenario_success /
    context_tokens / total_tokens / CR（12 配置，n_per_length=5，seed=0）

用法：
    source exp/env.sh
    source exp/env.api.sh   # L2 需要 API key
    python3 exp/scripts/run_ablation_metrics.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_l2 import aggregate_rows, answerable_keys  # noqa: E402
from src.agent.cache import ResponseCache  # noqa: E402
from src.agent.llm import build_llm  # noqa: E402
from src.agent.loop import MemoryAgent  # noqa: E402
from src.agent.prompt import askable_slots  # noqa: E402
from src.common import dump_json, get_logger, load_yaml, path_of, set_seed  # noqa: E402
from src.eval.runners import make_selector, precompute_vectors, run_l1  # noqa: E402
from src.memory.embed import embed_segments, embed_split  # noqa: E402
from src.memory.long_history import build_scenarios  # noqa: E402
from src.memory.slice import load_segments  # noqa: E402
from src.memory.types import LongScenario  # noqa: E402
from src.scorer.dataset import build_dataset, split_by_dialogue  # noqa: E402
from src.scorer.train import train  # noqa: E402

log = get_logger("ablation_metrics")

GRIDS = {
    "num_layers": ("model", [1, 2, 3, 4]),
    "lr": ("train", [1e-4, 3e-4, 1e-3, 3e-3]),
    "weight_decay": ("train", [0.0, 1e-5, 1e-4, 1e-3]),
}


def _train_model(base, section, factor, value, seed, tr_full):
    cfg = json.loads(json.dumps(base))
    cfg["train"]["seed"] = seed
    cfg[section][factor] = value
    tr_ds, va_ds = split_by_dialogue(tr_full, 0.1, seed)
    model, hist = train(cfg, tr_ds, va_ds, verbose=False)
    return model, hist


def _l2_rows_for_model(model, scenarios, vec_cache, llm, cache, max_slots,
                       budget, reserve_recent, max_new_tokens):
    agent = MemoryAgent(
        llm=llm, scorer_model=model, budget=budget,
        reserve_recent=reserve_recent, cache=cache,
        max_new_tokens=max_new_tokens,
    )
    rows = []
    for sc in scenarios:
        ask = sorted(askable_slots(sc.gold_state or {}))[:max_slots]
        vecs = vec_cache[sc.scenario_id]
        for slot in ask:
            t = agent.run_turn(sc, "B2", full_context=False, slot=slot, vecs=vecs)
            if t.meta.get("skipped"):
                continue
            rows.append({
                "scenario_id": t.scenario_id,
                "length": sc.target_len,
                "selector": t.selector,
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
            })
    return rows


def _oracle_rows(scenarios, vec_cache, llm, cache, max_slots, budget,
                 reserve_recent, max_new_tokens):
    agent = MemoryAgent(
        llm=llm, scorer_model=None, budget=budget,
        reserve_recent=reserve_recent, cache=cache,
        max_new_tokens=max_new_tokens,
    )
    rows = []
    for sc in scenarios:
        ask = sorted(askable_slots(sc.gold_state or {}))[:max_slots]
        oracle_segs = [x for x in sc.bank if x.dialogue_id == sc.dialogue_id]
        if not oracle_segs or not ask:
            continue
        ov = embed_segments(oracle_segs)
        for slot in ask:
            t = agent.run_turn(
                LongScenario(
                    scenario_id=sc.scenario_id + "_ORACLE",
                    dialogue_id=sc.dialogue_id, bank=oracle_segs,
                    query=sc.query, gold_state=sc.gold_state,
                    needle_id=sc.needle_id, meta={}, target_len=1),
                "B0", full_context=True, slot=slot, vecs=ov)
            if t.meta.get("skipped"):
                continue
            rows.append({
                "scenario_id": t.scenario_id.replace("_ORACLE", ""),
                "length": sc.target_len,
                "selector": "ORACLE",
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
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--l1-n-per-length", type=int, default=30)
    ap.add_argument("--l2-n-per-length", type=int, default=5)
    ap.add_argument("--l2-max-slots", type=int, default=2)
    ap.add_argument("--l2-seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--skip-l2", action="store_true")
    ap.add_argument("--tag", default="ablation_metrics")
    args = ap.parse_args()

    set_seed(0)
    t0 = time.time()
    base = load_yaml("configs/scorer.yaml")

    tr = load_segments("train")
    tr_full = build_dataset(tr, embed_split("train", tr))
    te = load_segments("test")

    l1_scen = build_scenarios(te, lengths=(128, 256, 512),
                              n_per_length=args.l1_n_per_length, seeds=(0,))
    l1_vec = precompute_vectors(l1_scen)
    log.info("L1 场景 %d 个", len(l1_scen))

    l2_scen = []
    l2_vec = {}
    oracle_rows = []
    llm = None
    cache = None
    reserve_recent = 2
    if not args.skip_l2:
        l2_scen = [s for s in build_scenarios(
            te, lengths=(128, 256, 512),
            n_per_length=args.l2_n_per_length, seeds=(args.l2_seed,))
            if askable_slots(s.gold_state or {})]
        l2_vec = {}
        for s in l2_scen:
            v = l1_vec.get(s.scenario_id)
            l2_vec[s.scenario_id] = v if v is not None else embed_segments(s.bank)
        log.info("L2 场景 %d 个", len(l2_scen))

    run_dir = path_of("runs", f"{time.strftime('%Y%m%d_%H%M%S')}_{args.tag}")
    run_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_l2 and l2_scen:
        cfg_agent = load_yaml("configs/agent.yaml")
        llm = build_llm(cfg_agent, max_new_tokens=24)
        # 不启用缓存：缓存命中时 prompt_tokens 退化为空白估数（偏小），
        # 会让不同配置的 total_tokens 不可比。本实验每次调用都要真实 usage。
        cache = None
        reserve_recent = cfg_agent["budget"].get("reserve_recent_turns", 2)
        oracle_rows = _oracle_rows(l2_scen, l2_vec, llm, cache,
                                   args.l2_max_slots, args.budget,
                                   reserve_recent, 24)
        log.info("ORACLE 行 %d", len(oracle_rows))

    l1_out: dict = {}
    l2_out: dict = {}
    for factor, (section, values) in GRIDS.items():
        for v in values:
            vs = str(v)
            l1_results = []
            l2_agg = None
            for seed in args.seeds:
                model, hist = _train_model(base, section, factor, v, seed, tr_full)
                sel = make_selector("B2", model=model)
                r = run_l1(l1_scen, sel, f"B2_{factor}={v}", budget=args.budget,
                           vec_cache=l1_vec)
                l1_results.append(r.summary())
                if not args.skip_l2 and seed == args.l2_seed:
                    rows = _l2_rows_for_model(
                        model, l2_scen, l2_vec, llm, cache,
                        args.l2_max_slots, args.budget, reserve_recent, 24)
                    all_rows = oracle_rows + rows
                    ans = answerable_keys(all_rows, baseline="ORACLE")
                    l2_agg = aggregate_rows(rows, ans, baseline="ORACLE")
            keys = ["CR", "Recall@budget", "NDCG@k", "fill_rate", "tokens"]
            agg = {k: {"mean": round(float(np.mean([x[k] for x in l1_results])), 4),
                       "std": round(float(np.std([x[k] for x in l1_results])), 4)}
                   for k in keys}
            l1_out.setdefault(factor, {})[vs] = agg
            if l2_agg is not None:
                l2_out.setdefault(factor, {})[vs] = l2_agg
            log.info("%s=%s | L1 CR %.4f ± %.4f | tok %.1f | L2 slot_acc %s",
                     factor, vs, agg["CR"]["mean"], agg["CR"]["std"],
                     agg["tokens"]["mean"],
                     f"{l2_agg['slot_acc']['mean']:.4f}" if l2_agg else "n/a")

    out = {
        "seeds": args.seeds,
        "l1_n_scenarios": len(l1_scen),
        "l2_n_scenarios": len(l2_scen),
        "l2_max_slots": args.l2_max_slots,
        "budget": args.budget,
        "l1": l1_out,
        "l2": l2_out,
        "seconds": round(time.time() - t0, 1),
    }
    dump_json(out, run_dir / "ablation_metrics.json")
    print(f"\n产物：{run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
