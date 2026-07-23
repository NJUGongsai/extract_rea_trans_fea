# 🧪 酶促反应转化特征提取 & 产物预测

基于 EnzymeCAGE 的思路，实现了一个 **3 阶段流水线**：

> 已知反应 A→B + 查询分子 X + 酶口袋结构 → **候选产物排序**

## 流水线总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                                                                     │
│  Phase 1: 原子映射 & 反应中心检测                                     │
│  ────────────────────────────────                                    │
│  已知反应 A>>B                                                      │
│      │                                                              │
│      ├─ MCS 最大公共子结构 → 底物↔产物原子对应                        │
│      └─ 反应中心 = 结构发生变化的原子集合                              │
│                                                                     │
│  Phase 2: 反应模板 & 候选产物生成                                     │
│  ────────────────────────────────                                    │
│  反应中心 + SMARTS → 反应模板                                        │
│      │                                                              │
│      └─ 模板应用到查询分子 X → 候选产物 Y₁, Y₂, ...                   │
│                                                                     │
│  Phase 3: 口袋几何约束排序                                            │
│  ────────────────────────────                                        │
│  酶口袋 3D 坐标 (GVP) + 反应中心权重                                  │
│      │                                                              │
│      ├─ pocket_w   = f(残基距口袋中心距离)                             │
│      ├─ substrate_w = f(是否反应中心原子)                              │
│      ├─ interaction = outer(pocket_w, substrate_w)                  │
│      └─ score = mean(interaction) → 排序                             │
│                                                                     │
│  输出: 按口袋匹配度排序的候选产物列表                                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## 目录结构

```
extract_rea_trans_fea/
├── src/
│   ├── pipeline.py           # Phase 1+2: 原子映射、反应中心、模板提取、候选产物
│   ├── pocket_scorer.py      # Phase 3: 口袋几何约束排序
│   ├── run_demo.py           # Phase 1+2 Demo (3 个反应示例)
│   └── run_full_demo.py      # Phase 1→2→3 端到端 Demo
├── data/
│   ├── enzyme/               # Q7M0V7 酶口袋数据
│   │   ├── gvp_pocket_feature.npz      # GVP 3D 坐标 [15残基, 3维]
│   │   ├── Q7M0V7_pocket.pdb           # 口袋 PDB 结构
│   │   ├── Q7M0V7_esm_c_pocket_node.npy # ESM-C pocket embedding [15, 1152]
│   │   ├── Q7M0V7_esm_c_sequence_node.npz  # ESM-C 全序列 embedding
│   │   └── Q7M0V7_esm_c_sequence_mean.npy  # ESM-C 序列均值
│   └── reaction/
│       ├── 4109.sdf           # 底物 2PG 3D 构象
│       ├── 5780.sdf           # 产物 PEP 3D 构象
│       └── molecules.csv      # 分子元数据
├── openspec/                  # 项目管理 (Comet workflow, 已归档)
└── README.md
```

## 快速开始

### 环境要求

```bash
pip install rdkit biopython numpy
```

### 运行端到端 Demo

```bash
cd src
python3 run_full_demo.py
```

### 运行 Phase 1+2 Demo

```bash
cd src
python3 run_demo.py
```

### 代码中调用

```python
from pipeline import predict_products
from pocket_scorer import rank_with_pocket

# Phase 1+2: 已知反应 + 查询分子 → 候选产物
result = predict_products(
    known_reaction="O=C(O)[C@@H](CO)OP(=O)(O)O>>C=C(OP(=O)(O)O)C(=O)O.O",
    query_smiles="O=C(O)[C@H](O)COP(=O)(O)O",
    template_radius=1,
)

# Phase 3: 口袋约束排序
result = rank_with_pocket(result, gvp_npz_path="../data/enzyme/gvp_pocket_feature.npz")
# result.candidates 现在按 score 降序排列
```

## 核心算法

### Phase 1: MCS 原子映射

使用 RDKit 的 `rdFMCS.FindMCS()` 计算底物和产物之间的最大公共子结构 (MCS)，建立原子-原子对应关系。

**局限**: MCS 不理解化学键的角色（酯氧 vs 醇羟基对 MCS 来说是同一个原子）。生产环境建议替换为 [RXNMapper](https://github.com/rxn-mapper)。

### Phase 2: 反应模板提取

从反应中心原子及其邻域构建 SMARTS 反应模板，然后通过 `AllChem.ReactionFromSmarts().RunReactants()` 在查询分子上搜索匹配位点。

### Phase 3: 口袋几何约束排序

**公式直接搬自 EnzymeCAGE** (`enzymecage/model.py: calculate_pocket_weights`):

```python
# 口袋残基权重: 距离口袋中心越近，权重越高
center = coords.mean(axis=0)                     # 口袋几何中心
distances = ||coords - center||₂                  # 每个残基到中心的距离
d_norm = (distances - d_min) / (d_max - d_min)   # 归一化到 [0, 1]
pocket_w = (1 - d_norm) / 5                       # 最终范围: [0, 0.2]

# 底物原子权重: 反应中心原子权重更高
substrate_w = 0.1 (非反应中心) 或 0.6 (反应中心)

# 交互矩阵: 口袋残基 × 底物原子
interaction = outer(substrate_w, pocket_w)        # [n_atoms, n_residues]
score = interaction.mean()                        # 标量，越高 = 匹配越好
```

**物理直觉**: 反应中心原子在口袋中心附近 → `0.6 × 0.2 = 0.12` (高分)；非反应中心原子在口袋边缘 → `0.1 × 0.01 = 0.001` (低分)。

## 验证结果

```
输入:  已知反应 2PG→PEP (烯醇化酶), 查询分子 3PG, 酶 Q7M0V7
Phase 1:  MCS 映射 9 个原子, 反应中心 = [C3, C4, O5]
Phase 2:  OH-on-CH 脱水模板 → 1 个候选产物
Phase 3:  Q7M0V7 口袋 (15残基, 中心残基 VAL49)
          interaction_weight = 0.023027
输出:    Rank 1 → O=C(O)C=[CH2]OP(=O)(O)O  =  PEP ✅
```

## 与 EnzymeCAGE 的关系

| 组件 | EnzymeCAGE 中的角色 | 本项目中的角色 |
|------|---------------------|---------------|
| DRFP (2048-bit) | 反应级指纹，concat 进 MLP | 仅了解原理，未用于排序 |
| GVP | 口袋 3D 图神经网络 | 直接使用 node_xyz 坐标 |
| ESM-C | 序列/残基 embedding | 预留（未用于打分） |
| Cross-Attention | 酶↔底物注意力建模 | 简化为 `outer(sub_w, pock_w).mean()` |
| SchNet | 分子 3D 编码 | 用 RDKit SDF 构象替代 |

**EnzymeCAGE 的完整前向传播**: GVP + SchNet → Cross-Attention → concat(DRFP, ESM) → MLP → sigmoid → 二分类

**本项目的简化版**: `outer(sub_w, pock_w).mean()` → 排序分数（纯几何，无神经网络）

## 已知局限

1. **MCS 原子映射** — 不区分化学键类型，仅在高度相似分子上可靠
2. **模板匹配** — 反应中心周围模式不同就匹配不到（如 2PG vs 3PG 的 OH 位置）
3. **无分子对接** — 用几何中心距离做代理，不考虑结合姿态和构象
4. **单酶测试** — 仅验证了 Q7M0V7，多酶需要 Cross-Attention

## 数据来源

- 酶结构: [EnzymeCAGE](https://github.com/GENTEL-lab/EnzymeCAGE) demo 数据
- 单条示例: [EnzymeCAGE-single-example](https://github.com/bgruiiii/EnzymeCAGE-single-example)
- 酶: Q7M0V7 (Clostridioides difficile 烯醇化酶), RHEA 10164

## 参考文献

- EnzymeCAGE: [GENTEL-lab/EnzymeCAGE](https://github.com/GENTEL-lab/EnzymeCAGE)
- DRFP: [reymond-group/drfp](https://github.com/reymond-group/drfp) | [论文](https://pubs.rsc.org/en/content/articlehtml/2022/dd/d1dd00006c)
- GVP: [Jing et al., Learning on Geometric Structure of Protein](https://openreview.net/forum?id=1YLJDv4963)
- ESM-C: [esm.models.esmc](https://github.com/facebookresearch/esm)
