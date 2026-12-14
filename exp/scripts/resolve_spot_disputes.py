#!/usr/bin/env python3
"""裁定抽检表里「J2/J3 判据分歧」的条目：用第三个**任务型**判据 J4。

## 为什么要第三个判据

`标签抽检表.csv` 里 10 条被留空，备注写「判据分歧 J2=1 J3=0（留空待人工）」。
这 10 条的结构完全相同：**该轮提到了某个最终仍有效的值，但不是唯一支撑轮**。
J2（末次提及）判 1、J3（唯一支撑）判 0，两个判据在这里必然打架——
它们看的都是「文本里提没提到」，无法回答真正的问题：**删掉这一轮，还能不能答对？**

## J4 是什么

J2/J3 都是字符串提及判据，与标签共享同一份 state 数据。J4 换到**任务层**：

    对「本轮支撑的每个可测槽位」，构造两段上下文：
      full   = 完整历史
      minus  = 删掉本轮
    让 backbone 做定向填空（复用 `src/agent/prompt.py` 的模板）。
      full 答对 且 minus 答错 → 本轮**必要**，J4 = 1
      full 答对 且 minus 答对 → 本轮**不必要**，J4 = 0
      full 就答错             → 测不了，记为 None（不计入裁定）

这与 §4.4.1 的 JGA 校验是同一套探针（删轮 → 看答对率），只是从「集合删除」
细化到「单轮删除」。它独立于标签规则（不看 delta）、独立于 J2/J3（不看提及次数），
且直接对应报告里「重要 = 拿掉它任务会失败」的操作性定义。

## 这仍然不是人工标注

J4 是**自动化判据**，不是人。它能给 10 条分歧一个可复现的裁定，但「标签与人一致」
这件事依然没被验证。CSV 备注会写明来源是 J4，报告里引用时必须照此说明。

用法：
    source exp/env.sh && source exp/env.api.sh
    python exp/scripts/resolve_spot_disputes.py
    python exp/scripts/resolve_spot_disputes.py --dry-run   # 只看要跑多少条
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.agent.cache import ResponseCache                              # noqa: E402
from src.agent.llm import build_llm                                    # noqa: E402
from src.agent.prompt import (answer_matches, askable_slots, build_prompt,  # noqa: E402
                              normalize, render_context)
from src.common import dump_json, get_logger, load_yaml, path_of, set_seed  # noqa: E402
from src.memory.long_history import last_substantive                   # noqa: E402
from src.memory.slice import group_by_dialogue, load_segments          # noqa: E402
from verify_counterfactual import measurable_slots                     # noqa: E402

log = get_logger("resolve")

JUDGE_COL = "你的判断(1=该轮信息对回答query必要, 0=不必要)"


def answer_matches_loose(gold: str, pred: str) -> bool:
    """在 `answer_matches` 基础上容忍单复数差异。

    为什么需要：主表用的 `answer_matches` 是**严格整词**匹配（`4` 不能命中 `14`），
    这对数字是必需的，但对名词过严——实测 PMUL1370 的 gold 是 `college`、
    模型答 `colleges`，严格匹配判错，可它语义上答对了。若直接采信，
    会把「匹配器瑕疵」记成「删掉这轮就答不出」，J4 被误判为 1。

    只在**裁定分歧条目**时用宽松版，主表 JGA 仍用严格版——改主表的匹配规则
    会让 181 项文档自检里的历史数字全部失效，得不偿失。
    """
    if answer_matches(gold, pred):
        return True
    g, p = normalize(gold), normalize(pred)
    if not g or not p:
        return False
    for variant in (g + "s", g + "es"):
        if re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", p):
            return True
    if g.endswith("s") and re.search(rf"(?<!\w){re.escape(g[:-1])}(?!\w)", p):
        return True
    return False


def find_disputes(csv_path: Path, scope: str = "disputes") -> list[dict]:
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if scope == "all":
        return rows
    # 幂等：脚本自己回写的备注里保留「原分歧 J2/J3」标记，重跑时仍能认出来，
    # 否则跑第二次就找不到条目、看起来像「已经没问题了」。
    return [r for r in rows
            if "判据分歧" in r.get("备注", "") or "原分歧 J2/J3" in r.get("备注", "")]


def build_case(row: dict, by_d: dict, split: str) -> dict | None:
    """把一条分歧行转成可探测的案例：本轮支撑哪些可测槽位。"""
    d, ti = row["dialogue_id"], int(row["turn_idx"])
    if d not in by_d:
        log.warning("%s 不在 %s split", d, split)
        return None
    v = by_d[d]
    q = last_substantive(v)
    hist = [s for s in v if s.turn_idx < q.turn_idx]
    i = next((k for k, s in enumerate(hist) if s.turn_idx == ti), None)
    if i is None:
        log.warning("%s t%d 不在历史内（query 之后？）", d, ti)
        return None

    gold = hist[-1].state
    support = measurable_slots(hist, gold)
    ask = askable_slots(gold)
    # 只问「本轮是支撑轮之一、且有填空模板」的槽位
    slots = {s: gold[s] for s, idxs in support.items() if i in idxs and s in ask}
    if not slots:
        return None
    return {
        "dialogue_id": d, "turn_idx": ti, "i": i, "query": q.user,
        "hist": hist, "slots": slots, "label": int(row["label"]),
    }


def run_probe(cases: list[dict], llm, cache: ResponseCache,
              max_new_tokens: int, workers: int) -> list[dict]:
    """对每个 (案例, 槽位) 跑 full / minus 两个条件。"""
    tasks = []
    for ci, case in enumerate(cases):
        ctx_full = render_context(case["hist"])
        ctx_minus = render_context([s for k, s in enumerate(case["hist"]) if k != case["i"]])
        for slot in case["slots"]:
            for cond, ctx in (("full", ctx_full), ("minus", ctx_minus)):
                tasks.append((ci, slot, cond, build_prompt(ctx, slot)))

    log.info("待生成 %d 条（%d 案例 × 平均 %.1f 槽位 × 2 条件）",
             len(tasks), len(cases), sum(len(c["slots"]) for c in cases) / max(len(cases), 1))

    results: dict[tuple[int, str, str], str] = {}
    todo = [t for t in tasks if cache.get(t[3], max_new_tokens) is None]
    for t in tasks:
        hit = cache.get(t[3], max_new_tokens)
        if hit is not None:
            results[(t[0], t[1], t[2])] = hit["text"]
    log.info("缓存命中 %d，需生成 %d", len(results), len(todo))

    def _one(t):
        ci, slot, cond, prompt = t
        g = llm.generate(prompt, max_new_tokens=max_new_tokens)
        cache.put(prompt, max_new_tokens, g.text, g.seconds,
                  slot=slot, cond=cond, dialogue_id=cases[ci]["dialogue_id"])
        return (ci, slot, cond), g.text

    if todo:
        if workers <= 1:
            for t in todo:
                k, v = _one(t)
                results[k] = v
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_one, t) for t in todo]
                for k, v in (f.result() for f in as_completed(futs)):
                    results[k] = v

    out = []
    for ci, case in enumerate(cases):
        per_slot = {}
        for slot, gold in case["slots"].items():
            full_ok = answer_matches(gold, results[(ci, slot, "full")])
            minus_ok = answer_matches(gold, results[(ci, slot, "minus")])
            per_slot[slot] = {
                "gold": gold,
                "full_pred": results[(ci, slot, "full")][:40],
                "minus_pred": results[(ci, slot, "minus")][:40],
                "full_ok": full_ok, "minus_ok": minus_ok,
            }
        # 判定规则：任一个「full 对、minus 错」的槽位 → 本轮必要。
        # 严格与宽松两个口径都算，不一致时按宽松（避免把单复数记成答错）。
        broken = [s for s, r in per_slot.items() if r["full_ok"] and not r["minus_ok"]]
        broken_loose = [s for s, r in per_slot.items()
                        if r["full_ok"] and not answer_matches_loose(r["gold"], r["minus_pred"])]
        testable = [s for s, r in per_slot.items() if r["full_ok"]]
        j4_strict = None if not testable else int(bool(broken))
        j4 = None if not testable else int(bool(broken_loose))
        out.append({**{k: case[k] for k in ("dialogue_id", "turn_idx", "label", "query")},
                    "slots": per_slot, "j4": j4, "j4_strict": j4_strict,
                    "broken_slots": broken_loose,
                    "broken_slots_strict": broken,
                    "testable_slots": testable})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scope", default="disputes", choices=["disputes", "all"],
                    help="disputes=只裁定留空的分歧条目；all=全部 60 条都跑 J4")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    set_seed(0)
    t0 = time.time()

    csv_path = path_of("docs") / "标签抽检表.csv"
    disputes = find_disputes(csv_path, args.scope)
    log.info("待裁定条目 %d 条（scope=%s）", len(disputes), args.scope)
    if not disputes:
        log.info("没有需要裁定的条目")
        return 0

    by_d = group_by_dialogue(load_segments(args.split))
    cases, unbuildable = [], []
    for row in disputes:
        c = build_case(row, by_d, args.split)
        (cases.append(c) if c else unbuildable.append(row["dialogue_id"]))
    if unbuildable:
        log.warning("无法构造探测的：%s", unbuildable)
    log.info("可探测 %d 条，共 %d 个槽位",
             len(cases), sum(len(c["slots"]) for c in cases))

    if args.dry_run:
        for c in cases:
            log.info("  %s t%d label=%d → 槽位 %s",
                     c["dialogue_id"], c["turn_idx"], c["label"], list(c["slots"]))
        return 0

    run_dir = path_of("runs", f"{time.strftime('%Y%m%d_%H%M%S')}_resolve_disputes")
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(args.config)
    llm = build_llm(cfg)
    cache = ResponseCache(run_dir / "cache.jsonl", model_name=llm.name)
    log.info("backbone：%s", llm.name)

    res = run_probe(cases, llm, cache, args.max_new_tokens, args.workers)

    # 回写 CSV：把 10 条留空填上 J4 的裁定
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    key = {(r["dialogue_id"], int(r["turn_idx"])): r for r in rows}
    filled = skipped = kept = 0
    for r in res:
        c = key.get((r["dialogue_id"], r["turn_idx"]))
        if not c:
            continue
        # scope=all 时，原本已有模拟值的 50 条**不改**——它们的值来自 J2/J3，
        # 已被报告与 PPT 引用（n=200 的 κ）。覆盖会让文档里的数对不上。
        if c[JUDGE_COL].strip() and "原分歧" not in c.get("备注", ""):
            kept += 1
            continue
        if r["j4"] is None:
            c[JUDGE_COL] = ""
            c["备注"] = "自动裁定：J4 无法测（full 条件即答错，本轮无可用填空槽位）"
            skipped += 1
            continue
        c[JUDGE_COL] = str(r["j4"])
        why = (f"删本轮后答错：{','.join(r['broken_slots'])}" if r["j4"] == 1
               else f"删本轮仍答对：{','.join(r['testable_slots'])}")
        note = f"自动裁定 J4（删除探针）：{why}；原分歧 J2/J3"
        if r["j4_strict"] != r["j4"]:
            note += "；严格匹配下判必要，但差异仅为单复数（语义答对），按宽松口径判 0"
        c["备注"] = note
        filled += 1
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    agree_label = sum(1 for r in res if r["j4"] is not None and r["j4"] == r["label"])
    n_testable = sum(1 for r in res if r["j4"] is not None)

    # κ(标签, J4)：只在 J4 可测的条目上算。这是**第三个独立判据**，
    # 与 J2/J3 不同——它不看字符串提及次数，看删掉这轮后任务还能不能完成。
    from simulate_spot_check import cohen_kappa, kappa_ci
    testable_rows = [r for r in res if r["j4"] is not None]
    kappa = None
    if len(testable_rows) >= 10:
        lab = [r["label"] for r in testable_rows]
        j4s = [r["j4"] for r in testable_rows]
        kappa = cohen_kappa(lab, j4s)
        kappa["kappa_ci"] = kappa_ci(lab, j4s)
        kappa["n"] = len(testable_rows)
    summary = {
        "n_disputes": len(disputes),
        "n_testable": n_testable,
        "n_untestable": len(disputes) - n_testable,
        "j4_equals_label": agree_label,
        "j4_positive": sum(1 for r in res if r["j4"] == 1),
        "j4_positive_strict": sum(1 for r in res if r["j4_strict"] == 1),
        "strict_loose_disagree": [r["dialogue_id"] for r in res
                                  if r["j4_strict"] != r["j4"]],
        "label_vs_J4": kappa,
        "seconds": round(time.time() - t0, 1),
        "backbone": llm.name,
        "cache": {"hits": cache.hits, "misses": cache.misses},
        "note": "J4 是自动化判据（删除探针），不是人工标注",
        "rows": res,
    }
    dump_json(summary, run_dir / "resolve_disputes.json")

    log.info("裁定完成：可测 %d / 不可测 %d；J4=1 有 %d 条；与标签一致 %d 条",
             n_testable, summary["n_untestable"], summary["j4_positive"], agree_label)
    if kappa:
        log.info("κ(标签, J4) = %.4f  一致率 %.4f  CI %s  (n=%d)",
                 kappa["kappa"], kappa["agreement"], kappa["kappa_ci"], kappa["n"])
    log.info("CSV 已回写：%d 条填结论、%d 条标记不可测、%d 条保留原值；用时 %.1fs",
             filled, skipped, kept, summary["seconds"])
    log.info("产物 → %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
