"""
Phase 3: Pocket-Constrained Candidate Scoring.

基于 EnzymeCAGE 的 interaction_weight 公式，用酶口袋的 3D 几何信息
对候选产物进行打分排序。

核心公式 (直接搬自 EnzymeCAGE model.py):
  pocket_w = (1 - d_norm) / 5                    # 距离口袋中心越近, 权重越高
  substrate_w = reacting_center * 0.5 + 0.1      # 反应中心原子权重更高
  interaction = outer(substrate_w, pocket_w)      # [n_atoms, n_residues]
  score = interaction.mean()                      # 平均交互强度
"""

import os
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from Bio.PDB import PDBParser

from pipeline import CandidateProduct, PipelineResult

# Amino acid three-letter to one-letter code
THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Pocket data loading
# ═══════════════════════════════════════════════════════════════════════════════

def parse_gvp_pocket(npz_path: str) -> Dict[str, np.ndarray]:
    """
    解析 GVP pocket feature npz 文件。

    Returns:
        dict with keys: node_xyz, node_s, node_v, edge_index, edge_s, edge_v,
                        protein_seq_index
    """
    data = np.load(npz_path, allow_pickle=True)
    return {
        'node_xyz': data['node_xyz'],                    # [n_res, 3]
        'node_s': data['node_s'],                        # [n_res, 6]
        'node_v': data['node_v'],                        # [n_res, 3, 3]
        'edge_index': data['edge_index'],                # [2, n_edges]
        'edge_s': data['edge_s'],                        # [n_edges, 32]
        'edge_v': data['edge_v'],                        # [n_edges, 1, 3]
        'protein_seq_index': data['protein_seq_index'],  # [n_res]
    }


def parse_pocket_pdb(pdb_path: str) -> List[Tuple[int, str, np.ndarray]]:
    """
    从 pocket PDB 提取残基信息。

    Returns:
        List of (residue_number, residue_name, ca_coord) for each pocket residue.
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pocket", pdb_path)

    residues = []
    for res in structure.get_residues():
        hetflag, resnum, _ = res.id
        if hetflag != ' ':  # skip HETATM (ligands, water, etc.)
            continue
        if res.resname not in THREE_TO_ONE:
            continue
        try:
            ca = res['CA']
            residues.append((int(resnum), res.resname, ca.get_coord()))
        except KeyError:
            continue

    return residues


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Weight computation (EnzymeCAGE formulas)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_pocket_weights(coords: np.ndarray) -> np.ndarray:
    """
    计算每个口袋残基的权重 (EnzymeCAGE model.py: calculate_pocket_weights).

    Args:
        coords: [n_residues, 3] Cα coordinates

    Returns:
        weights: [n_residues] 范围 [0, 0.2], 越靠近几何中心权重越高
    """
    n = len(coords)
    center_of_mass = coords.mean(axis=0)
    distances = np.linalg.norm(coords - center_of_mass, axis=1)

    d_min, d_max = distances.min(), distances.max()
    if d_max == d_min:
        return np.ones(n) * 0.1  # all residues equidistant → uniform

    d_norm = (distances - d_min) / (d_max - d_min)
    pocket_weight = (1 - d_norm) / 5  # range: [0, 0.2]

    return pocket_weight


def compute_substrate_weights(
    n_atoms: int,
    reacting_center_indices: List[int],
) -> np.ndarray:
    """
    计算底物每个原子的权重 (EnzymeCAGE model.py L250-252).

    Args:
        n_atoms: 底物原子总数
        reacting_center_indices: 反应中心原子索引列表

    Returns:
        weights: [n_atoms] 范围 [0.1, 0.6]
                反应中心原子=0.6, 非中心原子=0.1
    """
    substrate_weight = np.ones(n_atoms) * 0.1
    for idx in reacting_center_indices:
        if 0 <= idx < n_atoms:
            substrate_weight[idx] = 0.6
    return substrate_weight


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Scoring
# ═══════════════════════════════════════════════════════════════════════════════

def score_interaction(
    substrate_weight: np.ndarray,
    pocket_weight: np.ndarray,
) -> float:
    """
    计算 substrate-pocket 交互强度分数。

    Args:
        substrate_weight: [n_atoms] 底物原子权重
        pocket_weight: [n_residues] 口袋残基权重

    Returns:
        score: 标量分数。越高 = 反应中心越靠近口袋核心。
    """
    interaction = np.outer(substrate_weight, pocket_weight)
    return float(interaction.mean())


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Ranking pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def rank_with_pocket(
    result: PipelineResult,
    gvp_npz_path: str,
    pdb_path: Optional[str] = None,
    verbose: bool = True,
) -> PipelineResult:
    """
    用口袋几何信息对候选产物排序。

    对每个候选产物:
      1. 用已知底物 (result.known_reaction 的底物侧) 的反应中心做 substrate_weight
      2. 从 GVP npz 加载口袋坐标做 pocket_weight
      3. 计算 interaction_weight = outer(sub_w, pock_w).mean()
      4. 按分数降序排列

    Args:
        result: Phase 1+2 的流水线输出 (含 candidates)
        gvp_npz_path: GVP pocket feature .npz 路径
        pdb_path: pocket PDB 路径 (仅用于展示残基信息, 可选)
        verbose: 是否打印详细信息

    Returns:
        PipelineResult with candidates sorted by score (high → low)
    """
    # Load pocket data
    gvp = parse_gvp_pocket(gvp_npz_path)
    coords = gvp['node_xyz']
    pocket_w = compute_pocket_weights(coords)

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"  🔬 Phase 3: 口袋约束排序")
        print(f"{'=' * 70}")
        print(f"\n  口袋残基数: {len(coords)}")
        print(f"  口袋几何中心: ({coords.mean(axis=0)[0]:.2f}, "
              f"{coords.mean(axis=0)[1]:.2f}, {coords.mean(axis=0)[2]:.2f})")
        print(f"  Pocket weights 范围: [{pocket_w.min():.4f}, {pocket_w.max():.4f}]")
        print(f"  口袋中心残基 (w={pocket_w.max():.4f}): ", end="")

        # Show top pocket residues
        if pdb_path and os.path.exists(pdb_path):
            residues = parse_pocket_pdb(pdb_path)
            top_idx = np.argmax(pocket_w)
            if top_idx < len(residues):
                rnum, rname, _ = residues[top_idx]
                print(f"{rname}{rnum}")
            # Show top 5
            print(f"  Top 5 口袋残基:")
            for idx in np.argsort(pocket_w)[::-1][:5]:
                if idx < len(residues):
                    rnum, rname, _ = residues[idx]
                    aa = THREE_TO_ONE.get(rname, '?')
                    ca = coords[idx]
                    print(f"    [{idx:2d}] {rname}{rnum} ({aa}) "
                          f"w={pocket_w[idx]:.4f}  "
                          f"d_to_center={np.linalg.norm(ca - coords.mean(axis=0)):.1f}Å")
        else:
            top_idx = np.argmax(pocket_w)
            print(f"residue {top_idx}")

    # Score each candidate
    if verbose:
        print(f"\n  📊 候选产物打分:")
        print(f"  {'Rank':<6} {'Score':<10} {'Product'}")
        print(f"  {'─'*6} {'─'*10} {'─'*40}")

    # Use the known reaction's substrate as reference for substrate_weight
    # (In practice, each candidate would have its own reaction center)
    # For now, estimate n_atoms from the known substrate
    from rdkit import Chem
    rxn_parts = result.known_reaction.split(">")
    substrate_smiles = rxn_parts[0].split(".")[0]
    substrate_mol = Chem.MolFromSmiles(substrate_smiles)
    n_atoms = substrate_mol.GetNumAtoms() if substrate_mol else 10

    # Use reaction center from the known reaction
    rc_reactants = result.reaction_center.reactant_indices
    reacting_center = rc_reactants[0] if rc_reactants and rc_reactants[0] else []

    substrate_w = compute_substrate_weights(n_atoms, reacting_center)

    # Score each candidate
    for candidate in result.candidates:
        candidate.score = score_interaction(substrate_w, pocket_w)

    # Sort by score descending
    result.candidates.sort(key=lambda c: c.score, reverse=True)

    # Re-rank
    for i, candidate in enumerate(result.candidates):
        candidate.rank = i + 1
        if verbose:
            print(f"  {candidate.rank:<6} {candidate.score:<10.6f} "
                  f"{candidate.product_smiles[:60]}")

    if verbose:
        if len(result.candidates) > 1:
            best = result.candidates[0]
            worst = result.candidates[-1]
            print(f"\n  🎯 最佳候选: [{best.rank}] {best.product_smiles} "
                  f"(score={best.score:.6f})")
            print(f"     分数差距: Δ={best.score - worst.score:.6f}")
        elif len(result.candidates) == 0:
            print(f"\n  ⚠️  无候选产物可排序")

    return result
