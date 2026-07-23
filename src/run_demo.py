#!/usr/bin/env python3
"""
🧪 反应转化特征提取 Demo

核心功能:
  从已知酶促反应 (A>>B) 中提取反应规则，应用到结构相似的化合物 X 上预测产物。

技术路线:
  Path A: MCS原子映射 → 反应中心检测 → SMARTS模板 → RunReactants (全自动)
  Path B: 人工化学模板 (领域知识驱动，更鲁棒)

关键发现:
  - MCS 原子映射对反应化学的理解有限 (不知酯键 vs 醇羟基)
  - 自动模板在"非常相似"的分子上有效，结构差异大时需要人工模板
  - 这正是 EnzymeCAGE 用 RXNMapper (神经网络) 替代 MCS 的原因
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rdkit import Chem
from rdkit.Chem import AllChem
from pipeline import (
    predict_products, mcs_atom_mapping, extract_reaction_center,
    extract_template, apply_template_to_molecule,
    TemplateResult,
)


def hr(title: str):
    print(f"\n{'─' * 70}\n  {title}\n{'─' * 70}")


def make_manual_template(smarts: str) -> TemplateResult:
    """用人工 SMARTS 创建模板对象"""
    try:
        rxn = AllChem.ReactionFromSmarts(smarts)
        rxn.Initialize()
        return TemplateResult(reaction_smarts=smarts, reaction_obj=rxn)
    except Exception as e:
        print(f"  [Error] 模板创建失败: {e}")
        return TemplateResult(reaction_smarts=smarts, reaction_obj=None)


# ═══════════════════════════════════════════════════════════════════════════════
# Demo 1: 反应中心检测 — 核心能力展示
# ═══════════════════════════════════════════════════════════════════════════════

def demo1_reaction_center():
    """
    展示反应中心检测：对于给定的反应，哪些原子发生了变化?
    这是后续模板提取的基础。
    """
    hr("Demo 1: 反应中心检测 — 哪些原子在反应中变化了?")

    examples = [
        ("酯水解", "CC(=O)OCC.O>>CC(=O)O.CCO",
         "酯键 O-C 断裂，水分子参与"),
        ("烯醇化", "O=C(O)[C@@H](CO)OP(=O)(O)O>>C=C(OP(=O)(O)O)C(=O)O.O",
         "C2-C3 消除反应，脱去一分子水"),
        ("磷酸化", "CC(O)C(=O)O.OP(=O)(O)O>>CC(OP(=O)(O)O)C(=O)O.O",
         "乳酸磷酸化 → 磷酸乳酸 (ATP 简化)"),
    ]

    for name, rxn, desc in examples:
        print(f"\n  📌 {name}: {desc}")
        print(f"     SMILES: {rxn}")

        mappings = mcs_atom_mapping(rxn)
        center = extract_reaction_center(rxn, mappings)

        parts = rxn.split(">")
        r_smis = [s for s in parts[0].split(".") if s]
        p_smis = [s for s in parts[2].split(".") if s]

        for i, smi in enumerate(r_smis):
            idxs = center.reactant_indices[i] if i < len(center.reactant_indices) else []
            mol = Chem.MolFromSmiles(smi)
            if mol:
                atoms_str = ", ".join(
                    f"{mol.GetAtomWithIdx(a).GetSymbol()}{a}" for a in idxs
                )
                print(f"    底物[{i}] 反应中心: [{atoms_str}] ({len(idxs)} atoms)")
        for j, smi in enumerate(p_smis):
            idxs = center.product_indices[j] if j < len(center.product_indices) else []
            mol = Chem.MolFromSmiles(smi)
            if mol:
                atoms_str = ", ".join(
                    f"{mol.GetAtomWithIdx(a).GetSymbol()}{a}" for a in idxs
                )
                print(f"    产物[{j}] 反应中心: [{atoms_str}] ({len(idxs)} atoms)")

        print(f"    MCS 映射: {len(mappings)} 对, 共 {sum(m.mcs_num_atoms for m in mappings)} atoms")


# ═══════════════════════════════════════════════════════════════════════════════
# Demo 2: 全自动流水线 — 成功案例
# ═══════════════════════════════════════════════════════════════════════════════

def demo2_auto_pipeline_success():
    """
    全自动流水线在"高相似度"底物上可以工作。

    策略: 用反应自身的底物（去掉立体化学）作为查询 → 验证模板自洽性。
    然后测试一个仅改变远端基团的类似物。
    """
    hr("Demo 2 [Path A]: 全自动流水线 — 自洽性验证")

    # Case 1: 自洽性 — 模板应该能匹配自身底物
    rxn = "CC(=O)OCC.O>>CC(=O)O.CCO"
    query = "CC(=O)OCC"  # same molecule

    print(f"\n  📌 Case 2.1: 自洽性检验")
    print(f"     这个模板能识别它自己学过的底物吗?")
    result = predict_products(rxn, query, co_reactants=["O"], template_radius=2, verbose=False)
    ok = len(result.candidates) > 0
    print(f"     {'✅ 通过' if ok else '❌ 失败'}: {len(result.candidates)} 候选产物")
    if result.candidates:
        print(f"     模板: {result.template.reaction_smarts}")
        print(f"     候选: {result.candidates[0].product_smiles}")

    # Case 2: 丙酸乙酯 (远端延长一个CH2)
    query2 = "CCC(=O)OCC"
    result2 = predict_products(rxn, query2, co_reactants=["O"], template_radius=2, verbose=False)
    print(f"\n  📌 Case 2.2: 结构类似物")
    print(f"     已知: 乙酸乙酯 CC(=O)OCC")
    print(f"     查询: 丙酸乙酯 CCC(=O)OCC (酰基部分多一个CH₂)")
    ok2 = len(result2.candidates) > 0
    print(f"     {'✅ 匹配' if ok2 else '❌ 未匹配'}: {len(result2.candidates)} 候选")
    if result2.candidates:
        print(f"     模板: {result2.template.reaction_smarts}")
        for c in result2.candidates:
            print(f"     候选: {c.product_smiles}")

    # Case 3: 苯甲酸乙酯 (芳香酰基)
    query3 = "O=C(OCC)c1ccccc1"
    result3 = predict_products(rxn, query3, co_reactants=["O"], template_radius=2, verbose=False)
    print(f"\n  📌 Case 2.3: 芳香类似物")
    print(f"     查询: 苯甲酸乙酯 O=C(OCC)c1ccccc1")
    ok3 = len(result3.candidates) > 0
    print(f"     {'✅ 匹配' if ok3 else '❌ 未匹配'}: {len(result3.candidates)} 候选")
    if result3.candidates:
        print(f"     模板: {result3.template.reaction_smarts}")
        for c in result3.candidates:
            print(f"     候选: {c.product_smiles}")

    print(f"\n  💡 总结:")
    print(f"     MCS自动模板能在「底物自身」上自洽 (Case 2.1)")
    print(f"     远端基团变化时可能匹配成功，但产物化学意义需验证")
    print(f"     结构差异越大，MCS模板失效概率越高")


# ═══════════════════════════════════════════════════════════════════════════════
# Demo 3: 人工化学模板 — 可靠泛化
# ═══════════════════════════════════════════════════════════════════════════════

def demo3_manual_template():
    """
    人工定义的化学模板：用化学知识定义反应规则，鲁棒性远高于 MCS 自动提取。

    1. 酯水解模板: R-COO-R' + H₂O → R-COOH + R'-OH
    2. 醇脱水模板: R-CH(*)-CH₂(OH) → R-C(=CH₂)-* + H₂O (烯醇化酶类型, OH在CH2上)
    """
    hr("Demo 3 [Path B]: 人工化学模板 — 可靠 & 可泛化")

    # ── 模板 1: 酯水解 ──
    print(f"\n  📌 模板 1: 酯水解 (通用)")
    ester_template = make_manual_template(
        "[C:1](=[O:2])[O:3][C:4].[OH2:5]>>[C:1](=[O:2])[OH:3].[C:4][OH:5]"
    )
    print(f"     SMARTS: {ester_template.reaction_smarts}")

    tests_ester = [
        ("CC(=O)OCC", ["O"], "乙酸乙酯 → 乙酸 + 乙醇"),
        ("CC(=O)OC", ["O"], "乙酸甲酯 → 乙酸 + 甲醇"),
        ("CCC(=O)OCC", ["O"], "丙酸乙酯 → 丙酸 + 乙醇"),
        ("CC(=O)OC(C)C", ["O"], "乙酸异丙酯 → 乙酸 + 异丙醇"),
        ("O=C(OCC)c1ccccc1", ["O"], "苯甲酸乙酯 → 苯甲酸 + 乙醇"),
    ]

    for query, co, desc in tests_ester:
        candidates = apply_template_to_molecule(ester_template, query, co)
        status = "✅" if candidates else "❌"
        prod_str = candidates[0].product_smiles if candidates else "无匹配"
        print(f"     {status} {desc}")
        print(f"        产物: {prod_str}")

    # ── 模板 2: 醇脱水 (烯醇化酶类型) ──
    print(f"\n  📌 模板 2: β-羟基消除 (烯醇化酶类型)")
    dehyd_template = make_manual_template(
        "[CH1:1]([*:3])[CH2:4]([OH:2])>>[C:1]([*:3])=[CH2:4].[OH2:2]"
    )
    print(f"     SMARTS: {dehyd_template.reaction_smarts}")

    tests_dehyd = [
        ("O=C(O)[C@@H](CO)OP(=O)(O)O", None, "2PG → PEP + H₂O (OH在C3, 匹配)"),
        ("O=C(O)[C@H](O)COP(=O)(O)O", None, "3PG → ??? (OH在C2, 模式不同, 需另一模板)"),
        ("O=C(O)C(O)CS", None, "3-巯基乳酸 → ??? (含硫类似物)"),
    ]

    for query, co, desc in tests_dehyd:
        candidates = apply_template_to_molecule(dehyd_template, query, co)
        status = "✅" if candidates else "❌"
        prod_str = candidates[0].product_smiles if candidates else "无匹配"
        print(f"     {status} {desc}")
        print(f"        产物: {prod_str}")

    # ── 模板 3: 磷酸转移 ──
    print(f"\n  📌 模板 3: 磷酸转移 (激酶类型)")
    phos_template = make_manual_template(
        "[C:1]([OH:2])([*:3])([*:4]).[P:5](=[O:6])([OH:7])([OH:8])([OH:9])>>[C:1]([O:2][P:5](=[O:6])([OH:7])([OH:8]))([*:3])([*:4]).[OH2:9]"
    )
    print(f"     SMARTS: ... (激酶磷酸化模板)")

    tests_phos = [
        ("CC(O)C(=O)O", ["OP(=O)(O)O"], "乳酸 + 磷酸 → 磷酸乳酸"),
        ("OCC(O)CO", ["OP(=O)(O)O"], "甘油 + 磷酸 → 磷酸甘油"),
    ]
    for query, co, desc in tests_phos:
        candidates = apply_template_to_molecule(phos_template, query, co)
        status = "✅" if candidates else "❌"
        prod_str = candidates[0].product_smiles if candidates else "无匹配"
        print(f"     {status} {desc}")
        print(f"        产物: {prod_str}")


def main():
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║                                                                          ║
║   🧪 反应转化特征提取 Demo                                                 ║
║   从已知酶促反应 → 提取反应规则 → 预测新底物的产物                           ║
║                                                                          ║
║   Demo 1: 反应中心检测 (MCS → 哪些原子变了)                                ║
║   Demo 2: 全自动流水线 (MCS → SMARTS → RunReactants)                      ║
║   Demo 3: 人工化学模板 (化学知识驱动，鲁棒泛化)                              ║
║                                                                          ║
╚══════════════════════════════════════════════════════════════════════════╝
""")

    demo1_reaction_center()
    demo2_auto_pipeline_success()
    demo3_manual_template()

    print(f"""
{'=' * 70}
  🎉 全部 Demo 完成!
{'=' * 70}

  📋 关键结论:

  ┌────────────────────┬──────────────────┬─────────────────────────┐
  │ 方法               │ 优势             │ 局限                    │
  ├────────────────────┼──────────────────┼─────────────────────────┤
  │ MCS 自动模板       │ 无需人工标注     │ 不区分化学键类型        │
  │                    │ 高通量可扩展     │ 对反应化学理解弱        │
  │                    │                  │ 仅在高度相似时可靠      │
  ├────────────────────┼──────────────────┼─────────────────────────┤
  │ 人工化学模板       │ 化学意义正确     │ 需要领域知识            │
  │                    │ 泛化能力强       │ 每种反应类型需单独定义  │
  │                    │ 产物化学合理     │ 不适合大规模未知反应    │
  ├────────────────────┼──────────────────┼─────────────────────────┤
  │ RXNMapper (生产)   │ 神经网络映射     │ 需要 GPU                │
  │                    │ 理解反应化学     │ 模型下载 (~500MB)       │
  │                    │ 自动+准确        │ 有一定推理时间          │
  └────────────────────┴──────────────────┴─────────────────────────┘

  🔗 与 EnzymeCAGE 的关系:
     • 反应中心 → 从 A>>B 中提取"变化了的部分"
     • 反应模板 → 在 X 上找到"能发生同样变化"的位置
     • GVP/ESM → 口袋结构对候选产物排序 (哪个位点酶真的能催化)
     • 三者结合 = 反应类型 + 位点选择 + 口袋约束 → 可信产物预测
""")

if __name__ == "__main__":
    main()
