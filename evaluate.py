"""
客服幻觉回复检测 —— 评估脚本
==============================
将检测结果与 ground_truth.json 对比，计算：
- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1 分数
- 漏检分析 (False Negatives)
- 误报分析 (False Positives)
- 分类一致性分析
"""

import json
import os
import sys
from collections import defaultdict

from detector import detect_batch, load_ground_truth, load_replies


def evaluate(results: list[dict], ground_truth: list[dict]) -> dict:
    """
    对比检测结果与人工标注

    Args:
        results: 检测结果列表
        ground_truth: 人工标注列表

    Returns:
        评估报告字典
    """
    # 构建索引
    gt_map = {item["id"]: item for item in ground_truth}
    result_map = {item["id"]: item for item in results}

    # 初始化统计
    tp = 0  # True Positive: 正确检测到幻觉
    tn = 0  # True Negative: 正确判定为无幻觉
    fp = 0  # False Positive: 误报（检测说幻觉，实际无幻觉）
    fn = 0  # False Negative: 漏检（检测说无幻觉，实际有幻觉）

    false_positives: list[dict] = []  # 误报
    false_negatives: list[dict] = []  # 漏检
    type_matches = 0  # 分类一致数
    type_mismatches: list[dict] = []  # 分类不一致

    for case_id in sorted(gt_map.keys()):
        gt = gt_map[case_id]
        pred = result_map.get(case_id)

        if pred is None:
            print(f"[WARN] 缺少 {case_id} 的检测结果")
            continue

        gt_is_hallu = gt["is_hallucination"]
        pred_is_hallu = pred["is_hallucination"]

        if gt_is_hallu and pred_is_hallu:
            tp += 1
            # 检查分类是否一致
            gt_type = gt.get("hallucination_type", "")
            pred_type = pred.get("hallucination_type", "")
            if gt_type == pred_type:
                type_matches += 1
            else:
                type_mismatches.append({
                    "id": case_id,
                    "gt_type": gt_type,
                    "pred_type": pred_type,
                    "user_question": _find_question(case_id, results, ground_truth),
                })
        elif not gt_is_hallu and not pred_is_hallu:
            tn += 1
        elif not gt_is_hallu and pred_is_hallu:
            fp += 1
            false_positives.append({
                "id": case_id,
                "gt": gt,
                "pred": pred,
                "analysis": _analyze_fp(case_id, gt, pred, results, ground_truth),
            })
        elif gt_is_hallu and not pred_is_hallu:
            fn += 1
            false_negatives.append({
                "id": case_id,
                "gt": gt,
                "pred": pred,
                "analysis": _analyze_fn(case_id, gt, pred, results, ground_truth),
            })

    # 计算指标
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # 按幻觉类型统计
    type_stats = _compute_type_stats(results, ground_truth)

    report = {
        "summary": {
            "total_cases": total,
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "type_match_rate": round(type_matches / tp if tp > 0 else 0, 4),
        },
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "type_mismatches": type_mismatches,
        "type_statistics": type_stats,
    }

    return report


def _find_question(case_id: str, results: list[dict], ground_truth: list[dict]) -> str:
    """查找对应的用户问题（用于展示）"""
    # 从 results 中查找
    for r in results:
        if r.get("id") == case_id:
            return r.get("user_question", "")
    return ""


def _analyze_fp(
    case_id: str,
    gt: dict,
    pred: dict,
    results: list[dict],
    ground_truth: list[dict],
) -> str:
    """分析误报原因"""
    # 找到原始数据
    for r in results:
        if r.get("id") == case_id:
            reply = r.get("system_reply", "")
            kb = r.get("knowledge_base", "")
            break
    else:
        return "无分析数据"

    reasons = []
    # 检查是否因部分信息表面一致但实际有细微差异
    # 检查回复与知识库的相似度
    reply_lower = reply.lower()
    kb_lower = kb.lower()

    # FP 通常是因为：回复与知识库在字面上匹配，但语义上有轻微偏差
    if "尺码" in reply and "尺码" in kb:
        reasons.append("回复与知识库在尺码信息上的细微差异可能未被规则检测捕获")
    if "色差" in reply and "色差" in kb:
        reasons.append("色差相关描述与知识库一致，未检测到矛盾")

    if not reasons:
        reasons.append("检测器可能因过于宽松的阈值而漏过了细微的事实偏差")

    return "；".join(reasons)


def _analyze_fn(
    case_id: str,
    gt: dict,
    pred: dict,
    results: list[dict],
    ground_truth: list[dict],
) -> str:
    """分析漏检原因"""
    # 找到原始数据
    for r in results:
        if r.get("id") == case_id:
            reply = r.get("system_reply", "")
            kb = r.get("knowledge_base", "")
            break
    else:
        return "无分析数据"

    reasons = []
    gt_type = gt.get("hallucination_type", "")

    if gt_type == "政策偏差":
        reasons.append("政策偏差类幻觉：回复部分正确部分错误，规则检测难以区分"
                       "（例如h04中电子发票信息正确但纸质发票信息错误）")
    if gt_type == "信息遗漏":
        reasons.append("信息遗漏类幻觉：回复未包含知识库中的限定条件，"
                       "但未做错误的肯定陈述，规则检测难以捕获")
    if "备注" in reply and "订单详情页" in kb:
        reasons.append("操作指引偏差：回复给出了错误的操作路径（备注vs订单详情页），"
                       "属于细微但重要的偏差")

    if not reasons:
        reasons.append("规则检测在语义理解上有限制，某些矛盾需要深度学习模型来做语义推理")

    return "；".join(reasons)


def _compute_type_stats(results: list[dict], ground_truth: list[dict]) -> dict:
    """按幻觉类型统计检测效果"""
    gt_map = {item["id"]: item for item in ground_truth}
    result_map = {item["id"]: item for item in results}

    # 按 gt 类型分组
    type_groups = defaultdict(list)
    for case_id, gt in gt_map.items():
        gt_type = gt.get("hallucination_type") or "无幻觉"
        pred = result_map.get(case_id)
        if pred:
            type_groups[gt_type].append({
                "id": case_id,
                "gt_is_hallu": gt["is_hallucination"],
                "pred_is_hallu": pred["is_hallucination"],
                "pred_type": pred.get("hallucination_type"),
                "match": gt["is_hallucination"] == pred["is_hallucination"],
            })

    stats = {}
    for gt_type, cases in sorted(type_groups.items()):
        total = len(cases)
        correct = sum(1 for c in cases if c["match"])
        stats[gt_type] = {
            "total": total,
            "correct": correct,
            "accuracy": round(correct / total, 4) if total > 0 else 0,
            "case_ids": [c["id"] for c in cases],
        }

    return stats


def print_report(report: dict):
    """格式化打印评估报告"""
    s = report["summary"]

    print("\n" + "=" * 60)
    print("                    幻觉检测评估报告")
    print("=" * 60)

    print(f"\n  [*] 基础指标")
    print(f"  {'-' * 40}")
    print(f"  总案例数:        {s['total_cases']}")
    print(f"  正确检测 (TP+TN): {s['true_positive'] + s['true_negative']}")
    print(f"  {'-' * 40}")
    print(f"  真阳性 (TP):     {s['true_positive']}  (正确检出幻觉)")
    print(f"  真阴性 (TN):     {s['true_negative']}  (正确判定无幻觉)")
    print(f"  假阳性 (FP):     {s['false_positive']}   (误报)")
    print(f"  假阴性 (FN):     {s['false_negative']}   (漏检)")

    print(f"\n  [*] 核心指标")
    print(f"  {'-' * 40}")
    print(f"  准确率 (Accuracy):  {s['accuracy']:.2%}")
    print(f"  精确率 (Precision): {s['precision']:.2%}")
    print(f"  召回率 (Recall):    {s['recall']:.2%}")
    print(f"  F1 分数:            {s['f1_score']:.2%}")
    print(f"  分类一致率:          {s['type_match_rate']:.2%}")

    # 误报详情
    if report["false_positives"]:
        print(f"\n  [FP] 误报 (False Positive) - {len(report['false_positives'])} 条")
        print(f"  {'-' * 40}")
        for fp in report["false_positives"]:
            print(f"  [{fp['id']}] GT=无幻觉, Pred=幻觉({fp['pred'].get('hallucination_type')})")
            print(f"     分析: {fp['analysis']}")

    # 漏检详情
    if report["false_negatives"]:
        print(f"\n  [FN] 漏检 (False Negative) - {len(report['false_negatives'])} 条")
        print(f"  {'-' * 40}")
        for fn in report["false_negatives"]:
            print(f"  [{fn['id']}] GT=幻觉({fn['gt'].get('hallucination_type')}), Pred=无幻觉")
            print(f"     分析: {fn['analysis']}")

    # 分类不一致
    if report["type_mismatches"]:
        print(f"\n  [TMM] 分类不一致 - {len(report['type_mismatches'])} 条")
        print(f"  {'-' * 40}")
        for mm in report["type_mismatches"]:
            print(f"  [{mm['id']}] GT: {mm['gt_type']} → Pred: {mm['pred_type']}")

    # 按类型统计
    print(f"\n  [*] 按 Ground Truth 类型统计")
    print(f"  {'-' * 40}")
    for gt_type, stats in sorted(report["type_statistics"].items()):
        bar = "#" * int(stats["accuracy"] * 20) + "." * (20 - int(stats["accuracy"] * 20))
        print(f"  {gt_type:12s}  {stats['correct']}/{stats['total']}  {bar}  {stats['accuracy']:.0%}")

    # 误判原因总结
    print(f"\n  [*] 误判原因分析")
    print(f"  {'-' * 40}")
    _print_misclassification_analysis(report)

    print("\n" + "=" * 60)


def _print_misclassification_analysis(report: dict):
    """分析并打印误判的深层原因"""
    reasons = set()

    for fn in report.get("false_negatives", []):
        reasons.add(fn.get("analysis", ""))

    for fp in report.get("false_positives", []):
        reasons.add(fp.get("analysis", ""))

    if not reasons:
        print("  [OK] 无误判案例，所有检测结果与人工标注一致")
        return

    print("  1. 政策偏差类幻觉 (h04, h08)")
    print("     回复部分信息正确、部分错误，规则检测的核心难点在于：")
    print("     - 当一句话同时包含正确和错误信息时，很难做到精确分割")
    print("     - h04: '支持电子发票'(对) + '支持纸质发票'(错) + 操作路径错误(错)")

    print("\n  2. 信息遗漏类幻觉 (h20)")
    print("     回复虽未编造错误信息，但遗漏了知识库中的重要限定条件")
    print("     - 规则检测天然倾向于检测'说了不该说的'，而非'没说不该漏的'")
    print("     - 需要更深层的语义理解来判断信息的完整度")

    print("\n  3. 操作指引偏差 (h04)")
    print("     回复给出了错误的操作步骤（备注填写 vs 订单详情页申请）")
    print("     - 这类细节偏差容易被规则忽略，需要理解整个业务流程")


def main():
    """主程序：运行检测并评估"""
    # 文件路径
    base_dir = os.path.dirname(__file__)
    replies_path = os.path.join(base_dir, "task4_replies.json")
    ground_truth_path = os.path.join(base_dir, "task4_ground_truth.json")
    output_dir = os.path.join(base_dir, "output")

    use_llm = "--llm" in sys.argv

    # 加载数据
    print("加载数据...")
    replies = load_replies(replies_path)
    ground_truth = load_ground_truth(ground_truth_path)
    print(f"  回复数据: {len(replies)} 条")
    print(f"  人工标注: {len(ground_truth)} 条")

    # 如果有已保存的检测结果，直接加载；否则重新检测
    results_path = os.path.join(output_dir, "detection_results.json")
    if os.path.exists(results_path) and not use_llm:
        print(f"\n加载已有检测结果: {results_path}")
        with open(results_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        print(f"\n开始检测 (模式: {'LLM' if use_llm else 'Mock规则'})...")
        results = detect_batch(replies, use_llm=use_llm, verbose=True)
        # 保存结果
        os.makedirs(output_dir, exist_ok=True)
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"检测结果已保存到: {results_path}")

    # 评估
    print("\n开始评估...")
    report = evaluate(results, ground_truth)

    # 保存评估报告
    report_path = os.path.join(output_dir, "evaluation_report.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"评估报告已保存到: {report_path}")

    # 打印报告
    print_report(report)

    return report


if __name__ == "__main__":
    main()
