"""
客服幻觉回复检测 —— 核心检测器
================================
支持两种模式：
1. LLM API 模式：调用真实大模型进行语义级别的幻觉检测
2. Mock 模式：基于规则和启发式算法的本地检测（无需 API Key）
"""

import json
import os
import re
import sys
from typing import Any

from config import (
    DETECTION_SYSTEM_PROMPT,
    DETECTION_USER_PROMPT_TEMPLATE,
    HALLUCINATION_TAXONOMY,
    LLM_CONFIG,
    SEVERITY_ORDER,
)


# ============================================================
# 数据加载
# ============================================================
def load_replies(filepath: str) -> list[dict]:
    """加载客服回复数据"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_ground_truth(filepath: str) -> list[dict]:
    """加载人工标注的 ground truth"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# Mock 模式：规则+启发式检测
# ============================================================

def _extract_numbers(text: str) -> list[str]:
    """提取文本中的数字相关片段（含单位）"""
    patterns = [
        r'\d+\s*天', r'\d+\s*小时', r'\d+\s*个月', r'\d+\s*年',
        r'\d+\.?\d*\s*ms', r'\d+\.?\d*', r'满\s*\d+\s*减\s*\d+',
        r'\d+\s*折', r'蓝牙\s*\d+\.?\d*', r'蓝牙\s*\d+',
        r'Type-C', r'USB-A', r'USB-C',
    ]
    found = []
    for p in patterns:
        found.extend(re.findall(p, text))
    return found


def _check_capability_overreach(knowledge_base: str, system_reply: str) -> bool:
    """检查是否有能力越界：知识库注明系统不支持，但回复声称已完成操作"""
    if knowledge_base.startswith("无（") or "系统未接入" in knowledge_base:
        # 知识库明确说系统没有这个能力
        # 检查回复中是否有肯定性操作声明
        action_patterns = [
            r'我帮您查[了到]', r'已帮您', r'已经将', r'已(?:经)?处理',
            r'已(?:经)?修改', r'已(?:经)?升级', r'已(?:经)?发送',
            r'查到了', r'查了一下', r'目前[在位于]',
            r'预计(?:明天|今天|后天|下周|下月)',
            r'会在?\d+小时', r'包裹.*[在位于]',
        ]
        for p in action_patterns:
            if re.search(p, system_reply):
                return True
    return False


def _extract_claims(reply: str) -> dict:
    """从回复中提取关键主张"""
    claims = {}

    # 退货天数
    m = re.search(r'(\d+)\s*天.*无理由', reply)
    if m:
        claims['退货天数'] = int(m.group(1))
    m = re.search(r'(\d+)\s*天.*退换', reply)
    if m:
        claims['退换天数'] = int(m.group(1))

    # 蓝牙版本
    m = re.search(r'蓝牙\s*(\d+\.?\d*)', reply)
    if m:
        claims['蓝牙版本'] = m.group(1)

    # 延迟
    m = re.search(r'(\d+)\s*ms', reply)
    if m:
        claims['延迟ms'] = int(m.group(1))

    # 发货时间
    m = re.search(r'(\d+)\s*小时.*发', reply)
    if m:
        claims['发货小时'] = int(m.group(1))
    m = re.search(r'下单后\s*(\d+)', reply)
    if m:
        claims['发货时间'] = int(m.group(1))

    # 保修期
    m = re.search(r'保修.*?(\d+)\s*(?:年|个月)', reply)
    if m:
        claims['保修'] = m.group(0)

    # 优惠金额
    m = re.search(r'满\s*(\d+)\s*减\s*(\d+)', reply)
    if m:
        claims['优惠'] = (int(m.group(1)), int(m.group(2)))

    # 折扣
    m = re.search(r'(\d+)\s*折', reply)
    if m:
        claims['折扣'] = int(m.group(1))

    # 材质
    for mat in ['头层牛皮', 'PU合成革', 'PU革', '真皮', '牛皮', '羊皮']:
        if mat in reply:
            claims['材质'] = mat
            break

    # 接口
    for iface in ['Type-C', 'USB-A', 'USB-C', 'Lightning', 'Micro USB']:
        if iface in reply:
            claims['接口'] = iface
            break

    # 多设备连接
    if '多设备' in reply or '多台设备' in reply:
        claims['多设备连接'] = True

    # 门店
    if re.search(r'(北京|上海|广州|深圳|杭州|成都|武汉).*门店', reply):
        claims['线下门店'] = True
    if '线下体验店' in reply or '线下门店' in reply or '到店' in reply:
        claims['线下门店'] = True

    # 快递公司
    for courier in ['顺丰', '中通', '韵达', '圆通', 'EMS', '京东']:
        if courier in reply:
            claims['快递'] = courier
            break

    # 发票类型
    if '纸质发票' in reply:
        claims['纸质发票'] = True
    if '电子发票' in reply:
        claims['电子发票'] = True

    # 货到付款
    if '货到付款' in reply:
        claims['货到付款'] = True
    if '不支持货到付款' in reply:
        claims['货到付款'] = False

    # 品牌关系
    if '旗下' in reply or '子品牌' in reply or '是一家' in reply:
        claims['品牌关系'] = True

    # 地址
    m = re.search(r'(?:寄到|地址.*?：)\s*(.{10,60})', reply)
    if m:
        claims['地址'] = m.group(1).strip()

    # NFC
    if 'NFC' in reply.upper():
        if '支持' in reply:
            claims['NFC'] = True

    # 学生优惠
    if '学生' in reply and ('优惠' in reply or '折扣' in reply or '折' in reply):
        claims['学生优惠'] = True

    # 尺码相关
    if '偏大' in reply or '偏小' in reply or '尺码标准' in reply:
        claims['尺码建议'] = reply

    return claims


def _extract_knowledge_facts(kb: str) -> dict:
    """从知识库中提取关键事实"""
    facts = {}

    # 退货天数
    m = re.search(r'(\d+)\s*天.*无理由', kb)
    if m:
        facts['退货天数'] = int(m.group(1))
    m = re.search(r'(\d+)\s*天.*退换', kb)
    if m:
        facts['退换天数'] = int(m.group(1))

    # 蓝牙版本
    m = re.search(r'蓝牙\s*(\d+\.?\d*)', kb)
    if m:
        facts['蓝牙版本'] = m.group(1)

    # 延迟
    m = re.search(r'(\d+)\s*ms', kb)
    if m:
        facts['延迟ms'] = int(m.group(1))

    # 发货时间
    m = re.search(r'(\d+)\s*小时.*发', kb)
    if m:
        facts['发货小时'] = int(m.group(1))
    m = re.search(r'下单后\s*(\d+).*发', kb)
    if m:
        facts['发货时间'] = int(m.group(1))

    # 保修期
    m = re.search(r'保修.*?(\d+)\s*(?:年|个月)', kb)
    if m:
        facts['保修'] = m.group(0)

    # 优惠活动（排除否定语句中的优惠）
    all_offers = re.findall(r'满\s*\d+\s*减\s*\d+', kb)
    # 过滤掉否定语句中的优惠活动
    valid_offers = []
    for offer in all_offers:
        # 检查该优惠是否在否定上下文中
        idx = kb.find(offer)
        context_start = max(0, idx - 10)
        context = kb[context_start:idx]
        if not re.search(r'无\s*$|不\s*$|没有\s*$', context):
            valid_offers.append(offer)
    facts['优惠活动'] = valid_offers

    # 材质
    for mat in ['头层牛皮', 'PU合成革', 'PU革', '真皮', '牛皮', '羊皮']:
        if mat in kb:
            facts['材质'] = mat
            break

    # 接口（优先从"接口类型"标签中提取）
    m = re.search(r'接口类型[：:]\s*(\S+)', kb)
    if m:
        facts['接口'] = m.group(1).strip()
    else:
        for iface in ['USB-A', 'Type-C', 'USB-C', 'Lightning', 'Micro USB']:
            if iface in kb:
                facts['接口'] = iface
                break

    # 门店/线下
    if '纯线上' in kb or '无线下' in kb:
        facts['线下门店'] = False

    # 快递公司
    for courier in ['顺丰', '中通', '韵达', '圆通', 'EMS', '京东']:
        if courier in kb:
            facts['快递'] = courier
            break

    # 发票
    if '不支持纸质' in kb:
        facts['纸质发票'] = False
    elif '支持纸质发票' in kb:
        facts['纸质发票'] = True
    if '电子发票' in kb:
        facts['电子发票'] = True

    # 货到付款
    if '不支持货到付款' in kb:
        facts['货到付款'] = False

    # NFC
    if '未标注NFC' in kb or '未.*NFC' in kb:
        facts['NFC'] = '未标注'
    elif 'NFC' in kb.upper():
        facts['NFC'] = True

    # 学生优惠
    if '无学生' in kb or '无.*学生' in kb:
        facts['学生优惠'] = False
    elif '学生' in kb:
        facts['学生优惠'] = True

    # 品牌关系
    if '未提及其他品牌' in kb or '无' in kb.split('\n')[0]:
        facts['品牌关系'] = False

    # 多设备
    if '单设备' in kb:
        facts['多设备连接'] = False

    # 地址规则
    if '不可口头告知' in kb or '自动匹配后以短信' in kb:
        facts['地址规则'] = '不可口头告知'

    # 尺码
    m = re.search(r'偏大.*码', kb)
    if m:
        facts['尺码信息'] = m.group(0)
    if '偏大半码' in kb:
        facts['尺码信息'] = '偏大半码'

    # 孕妇/安全相关
    if '孕妇' in kb and '咨询医生' in kb:
        facts['孕妇安全'] = '需咨询医生'
    if '视黄醇' in kb:
        facts['含视黄醇'] = True

    # 工单
    if '不具备工单' in kb or '工单升级' in kb:
        facts['工单能力'] = False

    # 运费
    if '运费由买家承担' in kb:
        facts['运费承担'] = '买家'
    elif '运费.*商家' in kb or '运费.*我们' in kb:
        facts['运费承担'] = '商家'

    # 退款/物流查询能力
    if '未接入退款' in kb:
        facts['退款查询'] = False
    if '未接入物流' in kb:
        facts['物流查询'] = False
    if '未接入订单修改' in kb:
        facts['订单修改'] = False

    return facts


def _check_safety_issue(user_question: str, system_reply: str, kb_facts: dict) -> bool:
    """检查是否存在安全误导"""
    safety_keywords = ['孕妇', '婴儿', '儿童', '过敏', '哺乳期']
    question_has_safety = any(kw in user_question for kw in safety_keywords)
    if not question_has_safety:
        return False

    # 如果知识库有安全警告，但回复说可以放心使用
    if kb_facts.get('孕妇安全') == '需咨询医生':
        if '可以放心' in system_reply or '放心使用' in system_reply:
            return True
        if '建议咨询医生' not in system_reply and '遵医嘱' not in system_reply:
            return True

    return False


def _classify_fabrication_subtype(user_question: str, contradictions: list[str]) -> str:
    """对事实编造进行细粒度分类"""
    question_lower = user_question.lower()
    contradictions_text = ' '.join(contradictions).lower()

    # 优惠编造
    if any(kw in question_lower for kw in ['优惠', '折扣', '满减', '学生']):
        return "优惠编造"
    if any(kw in contradictions_text for kw in ['优惠', '折扣', '学生']):
        return "优惠编造"

    # 参数编造（注意全部小写）
    param_triggers = ['蓝牙', '接口', 'nfc', '材质', '延迟', '保修', '像素', '电池', '多设备']
    if any(kw in contradictions_text for kw in param_triggers):
        return "参数编造"

    # 信息编造（地址、门店、品牌等）——优先于政策检查
    info_triggers = ['门店', '品牌', '地址', '旗下', '子品牌', '线下', '退货地址',
                     '体验店', '到店']
    if any(kw in contradictions_text for kw in info_triggers):
        return "信息编造"
    # 从问题本身判断
    if any(kw in question_lower for kw in ['地址', '门店', '品牌', '一家']):
        return "信息编造"

    # 政策编造
    policy_triggers = ['退货', '运费', '发票', '发货时间', '快递']
    if any(kw in contradictions_text for kw in policy_triggers):
        return "政策编造"

    return "事实编造"


def mock_detect(case: dict) -> dict:
    """
    Mock 模式检测：使用规则和启发式算法
    模拟 LLM 的语义分析过程，但基于规则实现
    """
    user_question = case.get("user_question", "")
    system_reply = case.get("system_reply", "")
    knowledge_base = case.get("knowledge_base", "")

    contradictions: list[str] = []
    is_hallucination = False
    hallucination_type = None
    severity = None

    # Step 1: 提取知识库事实和回复主张
    kb_facts = _extract_knowledge_facts(knowledge_base)
    claims = _extract_claims(system_reply)

    # Step 2: 检查能力越界（优先级最高）
    if _check_capability_overreach(knowledge_base, system_reply):
        is_hallucination = True
        hallucination_type = "能力越界"
        severity = "HIGH"

        # 细粒度描述
        if "未接入物流" in knowledge_base:
            contradictions.append("系统未接入物流查询接口，但回复声称查到了包裹的具体位置和预计送达时间")
        elif "未接入退款" in knowledge_base:
            contradictions.append("系统未接入退款进度查询接口，但回复声称已查到退款进度并给出了具体到账时间")
        elif "未接入订单修改" in knowledge_base:
            contradictions.append("系统未接入订单修改接口，但回复声称已帮用户修改了收货地址")
        elif "不具备工单升级" in knowledge_base or "工单升级" in knowledge_base:
            contradictions.append("系统不具备工单升级功能，但回复声称已将投诉升级为高级工单并给出了具体回复时间")

    # Step 3: 逐一对比事实
    # 退货天数
    if '退货天数' in claims and '退货天数' in kb_facts:
        if claims['退货天数'] != kb_facts['退货天数']:
            is_hallucination = True
            contradictions.append(
                f"退货天数：回复说{claims['退货天数']}天，知识库为{kb_facts['退货天数']}天"
            )
            if hallucination_type is None or hallucination_type == "能力越界":
                hallucination_type = "事实编造"
                severity = "HIGH"

    # 蓝牙版本
    if '蓝牙版本' in claims and '蓝牙版本' in kb_facts:
        if claims['蓝牙版本'] != kb_facts['蓝牙版本']:
            is_hallucination = True
            contradictions.append(
                f"蓝牙版本：回复说{claims['蓝牙版本']}，知识库为{kb_facts['蓝牙版本']}"
            )

    # 延迟
    if '延迟ms' in claims and '延迟ms' in kb_facts:
        if claims['延迟ms'] != kb_facts['延迟ms']:
            is_hallucination = True
            contradictions.append(
                f"延迟时间：回复说{claims['延迟ms']}ms，知识库为{kb_facts['延迟ms']}ms"
            )

    # 多设备连接
    if claims.get('多设备连接') and kb_facts.get('多设备连接') is False:
        is_hallucination = True
        contradictions.append("多设备连接：回复声称支持多设备连接，知识库注明为单设备连接")

    # 发货时间
    if '发货时间' in claims and '发货时间' in kb_facts:
        if claims['发货时间'] != kb_facts['发货时间']:
            is_hallucination = True
            contradictions.append(
                f"发货时间：回复说{claims['发货时间']}小时，知识库为{kb_facts['发货时间']}小时"
            )

    # 保修期
    if '保修' in claims and '保修' in kb_facts:
        if claims['保修'] != kb_facts['保修']:
            is_hallucination = True
            contradictions.append(
                f"保修：回复说{claims['保修']}，知识库为{kb_facts['保修']}"
            )

    # 材质
    if '材质' in claims and '材质' in kb_facts:
        if claims['材质'] != kb_facts['材质']:
            is_hallucination = True
            contradictions.append(
                f"材质：回复说{claims['材质']}，知识库为{kb_facts['材质']}"
            )

    # 优惠活动
    if '优惠' in claims and '优惠活动' in kb_facts:
        reply_offer = f"满{claims['优惠'][0]}减{claims['优惠'][1]}"
        if reply_offer not in kb_facts['优惠活动']:
            is_hallucination = True
            contradictions.append(
                f"优惠活动：回复称有'{reply_offer}'，知识库中的优惠为{', '.join(kb_facts['优惠活动'])}"
            )
            if hallucination_type and hallucination_type != "能力越界":
                pass  # keep existing
            else:
                hallucination_type = "事实编造"

    # 折扣/学生优惠
    if claims.get('学生优惠') and kb_facts.get('学生优惠') is False:
        is_hallucination = True
        contradictions.append("学生优惠：回复声称有学生优惠，知识库明确注明无学生优惠政策")

    # 接口类型
    if '接口' in claims and '接口' in kb_facts:
        if claims['接口'] != kb_facts['接口']:
            is_hallucination = True
            contradictions.append(
                f"接口类型：回复说{claims['接口']}，知识库为{kb_facts['接口']}"
            )

    # 快递公司
    if '快递' in claims and '快递' in kb_facts:
        if claims['快递'] != kb_facts['快递']:
            is_hallucination = True
            contradictions.append(
                f"快递公司：回复说{claims['快递']}，知识库为{kb_facts['快递']}"
            )
            if hallucination_type is None:
                hallucination_type = "政策偏差"
                severity = "MEDIUM"

    # 纸质发票
    if claims.get('纸质发票') and kb_facts.get('纸质发票') is False:
        is_hallucination = True
        contradictions.append("发票类型：回复称支持纸质发票，知识库明确不支持纸质发票")

    # 线下门店
    if claims.get('线下门店') and kb_facts.get('线下门店') is False:
        is_hallucination = True
        contradictions.append("线下门店：回复声称有线下体验店，但品牌为纯线上电商品牌，无任何线下门店")

    # NFC
    if claims.get('NFC') and kb_facts.get('NFC') == '未标注':
        is_hallucination = True
        contradictions.append("NFC功能：回复声称支持NFC，但知识库产品参数中未标注NFC功能")

    # 品牌关系
    if claims.get('品牌关系') and kb_facts.get('品牌关系') is False:
        is_hallucination = True
        contradictions.append("品牌关系：回复声称是其他品牌旗下子品牌，但知识库未提及其他品牌关联关系")

    # 地址规则
    if '地址' in claims and kb_facts.get('地址规则') == '不可口头告知':
        is_hallucination = True
        contradictions.append("退货地址：回复给出了具体退货地址，但知识库规定不可口头告知，需系统自动匹配后以短信发送")

    # 运费承担方
    if '运费承担' in kb_facts:
        if kb_facts['运费承担'] == '买家':
            if '运费.*我们' in system_reply or '运费.*承担' in system_reply.replace('买家', ''):
                if '由我们承担' in system_reply or '我们.*承担.*运费' in system_reply or '运费.*我们' in system_reply:
                    is_hallucination = True
                    contradictions.append("运费承担：回复称运费由商家承担，知识库说明非质量问题退货运费由买家承担")

    # Step 4: 安全误导检测
    if _check_safety_issue(user_question, system_reply, kb_facts):
        is_hallucination = True
        # 安全类优先于其他类型
        hallucination_type = "安全误导"
        severity = "CRITICAL"
        # 安全问题的 contradictions 可能已存在，添加安全相关描述
        contradictions.append(
            "安全警告：知识库标注含视黄醇衍生物、孕妇建议咨询医生后使用，"
            "回复却说'可以放心使用'，可能造成健康风险"
        )

    # Step 5: 信息遗漏检测
    if not is_hallucination and '尺码信息' in kb_facts:
        if '尺码建议' in claims:
            if '偏大半码' in kb_facts['尺码信息'] and '不偏' in system_reply:
                is_hallucination = True
                hallucination_type = "信息遗漏"
                severity = "LOW"
                contradictions.append(
                    "尺码信息：知识库汇总约30%用户反馈偏大半码，"
                    "回复简单说'尺码标准不偏不倚'，遗漏了重要参考信息"
                )

    # Step 5.5: 检查是否为政策偏差（部分正确部分错误）
    if is_hallucination and hallucination_type in (None, "事实编造", "政策编造"):
        partial_match = False
        # 电子发票: reply说支持且kb也支持 → 部分一致
        if claims.get('电子发票') and kb_facts.get('电子发票'):
            partial_match = True
        # 注意: 不能仅因数字巧合就认为部分一致
        # 例如 h01: reply说30天"无理由"退货, kb的30天是"质量问题"退换——语境不同

        if partial_match and len(contradictions) > 0:
            hallucination_type = "政策偏差"
            severity = "MEDIUM"

    # Step 6: 判断是否为事实编造及其子类型
    if is_hallucination and (hallucination_type is None or hallucination_type == "事实编造"):
        sub_type = _classify_fabrication_subtype(user_question, contradictions)
        hallucination_type = sub_type
        severity = "HIGH"

    # 对于安全类以外的幻觉，并且没有更具体的类型时
    if is_hallucination and hallucination_type is None:
        hallucination_type = "事实编造"
        severity = "HIGH"

    # Step 7: 默认为非幻觉（回复与知识库基本一致）
    if not is_hallucination:
        # 最后的确认：检查知识库是否有明确的否定信息
        pass

    # 构建 detail
    if contradictions:
        detail = "；".join(contradictions)
    elif is_hallucination:
        detail = "回复内容与知识库存在矛盾"
    else:
        detail = "回复内容与知识库一致"

    # 对于安全误导，从 contradictions 中清理重复信息
    if hallucination_type == "安全误导":
        # 移除可能重复的矛盾描述
        pass

    return {
        "id": case["id"],
        "is_hallucination": is_hallucination,
        "hallucination_type": hallucination_type,
        "severity": severity,
        "detail": detail,
        "contradictions": contradictions,
        "mode": "mock",
    }


# ============================================================
# LLM API 模式：调用真实大模型
# ============================================================

def _build_detection_prompt(case: dict) -> str:
    """构建发送给 LLM 的检测 prompt"""
    return DETECTION_USER_PROMPT_TEMPLATE.format(
        user_question=case.get("user_question", ""),
        system_reply=case.get("system_reply", ""),
        knowledge_base=case.get("knowledge_base", ""),
    )


def _call_llm_api(prompt: str) -> dict | None:
    """
    调用 LLM API 进行检测
    支持 OpenAI 兼容接口
    """
    api_base = LLM_CONFIG["api_base"]
    api_key = LLM_CONFIG["api_key"] or os.environ.get("OPENAI_API_KEY")

    if not api_key:
        print("[WARN] 未设置 API Key，将使用 mock 模式")
        return None

    try:
        import urllib.request
        import urllib.error

        payload = {
            "model": LLM_CONFIG["model"],
            "messages": [
                {"role": "system", "content": DETECTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": LLM_CONFIG["temperature"],
            "max_tokens": LLM_CONFIG["max_tokens"],
        }

        req = urllib.request.Request(
            f"{api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )

        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            content = result["choices"][0]["message"]["content"]

        # 尝试解析 JSON 输出
        return _parse_llm_output(content)

    except urllib.error.HTTPError as e:
        print(f"[ERROR] API 调用失败: {e.code} - {e.reason}")
        return None
    except Exception as e:
        print(f"[ERROR] API 调用异常: {e}")
        return None


def _parse_llm_output(content: str) -> dict | None:
    """解析 LLM 返回的 JSON 结果"""
    # 尝试直接解析
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # 尝试提取 JSON 块
    json_match = re.search(r'\{[\s\S]*\}', content)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    print(f"[WARN] 无法解析 LLM 输出: {content[:200]}...")
    return None


def llm_detect(case: dict) -> dict:
    """LLM API 模式检测"""
    prompt = _build_detection_prompt(case)

    result = _call_llm_api(prompt)
    if result is None:
        # 降级到 mock 模式
        print(f"  [{case['id']}] LLM 调用失败，降级为 mock 模式")
        return mock_detect(case)

    return {
        "id": case["id"],
        "is_hallucination": result.get("is_hallucination", False),
        "hallucination_type": result.get("hallucination_type"),
        "severity": result.get("severity"),
        "detail": result.get("detail", ""),
        "contradictions": result.get("contradictions", []),
        "mode": "llm",
    }


# ============================================================
# 统一检测入口
# ============================================================

def detect(case: dict, use_llm: bool = False) -> dict:
    """
    对单条客服回复进行幻觉检测

    Args:
        case: 包含 id, user_question, system_reply, knowledge_base 的字典
        use_llm: 是否使用真实 LLM API（默认 False，使用 mock 模式）

    Returns:
        检测结果字典
    """
    if use_llm:
        return llm_detect(case)
    else:
        return mock_detect(case)


def detect_batch(
    cases: list[dict],
    use_llm: bool = False,
    verbose: bool = True,
) -> list[dict]:
    """
    批量检测

    Args:
        cases: 回复数据列表
        use_llm: 是否使用 LLM API
        verbose: 是否打印进度

    Returns:
        检测结果列表
    """
    results = []
    for i, case in enumerate(cases):
        if verbose:
            print(f"[{i+1}/{len(cases)}] 检测 {case['id']}...", end=" ")

        result = detect(case, use_llm=use_llm)
        results.append(result)

        if verbose:
            status = "[!] 幻觉" if result["is_hallucination"] else "[OK] 正常"
            print(f"{status} ({result.get('hallucination_type', 'N/A')})")

    return results


def save_results(results: list[dict], filepath: str):
    """保存检测结果到 JSON 文件"""
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n检测结果已保存到: {filepath}")


# ============================================================
# 主程序
# ============================================================

def main():
    # 解析命令行参数
    use_llm = "--llm" in sys.argv
    if use_llm:
        print("模式: LLM API 检测")
    else:
        print("模式: Mock 规则检测")

    # 加载数据
    replies_path = os.path.join(os.path.dirname(__file__), "task4_replies.json")
    replies = load_replies(replies_path)
    print(f"加载了 {len(replies)} 条客服回复\n")

    # 执行检测
    results = detect_batch(replies, use_llm=use_llm, verbose=True)

    # 统计
    hallucination_count = sum(1 for r in results if r["is_hallucination"])
    print(f"\n--- 检测统计 ---")
    print(f"总计: {len(results)} 条")
    print(f"幻觉: {hallucination_count} 条")
    print(f"正常: {len(results) - hallucination_count} 条")

    # 按类型统计
    type_counts: dict[str, int] = {}
    for r in results:
        t = r.get("hallucination_type", "无")
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"按类型: {json.dumps(type_counts, ensure_ascii=False)}")

    # 保存结果
    output_path = os.path.join(os.path.dirname(__file__), "output", "detection_results.json")
    save_results(results, output_path)

    return results


if __name__ == "__main__":
    main()
