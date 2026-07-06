"""構造式の描画（SVG 生成）。

Pillow / cairo に依存せず動くよう、RDKit の `rdMolDraw2D.MolDraw2DSVG` を使って
SVG 文字列を返す。UI 層はこの文字列を HTML として埋め込むだけでよい。
解離基のハイライト（参照ページの部分構造強調表示に相当）にも対応する。
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

# 酸性=赤系、塩基性=青系（参照ソフトの慣習に合わせる）。
ACID_COLOR = (1.0, 0.55, 0.55)
BASE_COLOR = (0.55, 0.70, 1.0)


def mol_to_svg(
    mol: Chem.Mol,
    width: int = 420,
    height: int = 320,
    highlight_atoms: Optional[Iterable[int]] = None,
    highlight_colors: Optional[Dict[int, Tuple[float, float, float]]] = None,
) -> str:
    """Mol を SVG 文字列に変換する。

    highlight_atoms / highlight_colors を渡すと該当原子を色付けする。
    """
    m = Chem.Mol(mol)
    # 2D 座標が無ければ生成（SMILES 由来の Mol は座標を持たない）。
    if m.GetNumConformers() == 0:
        AllChem.Compute2DCoords(m)

    atoms = list(highlight_atoms) if highlight_atoms else []
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.addStereoAnnotation = True

    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        m,
        highlightAtoms=atoms,
        highlightAtomColors=highlight_colors or {},
    )
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    # Streamlit の HTML 埋め込みで扱いやすいよう XML 宣言を除去。
    return svg.replace("<?xml version='1.0' encoding='iso-8859-1'?>", "").strip()


def ionization_state_highlight(
    sites: Iterable,
    fractions: Iterable[float],
) -> Tuple[list, Dict[int, Tuple[float, float, float]]]:
    """イオン化率に応じて濃淡を付けた (原子リスト, 色マップ) を作る。

    fraction=0（中性）はほぼ白、fraction=1（完全イオン化）は濃い赤/青。
    「その pH でどこが・どのくらいイオン化しているか」を構造上で示す。
    """
    strong_acid = (0.85, 0.15, 0.15)
    strong_base = (0.15, 0.35, 0.90)
    atoms: list = []
    colors: Dict[int, Tuple[float, float, float]] = {}
    for site, frac in zip(sites, fractions):
        base = strong_acid if site.kind == "acid" else strong_base
        # 白 → 濃色 をイオン化率で線形補間（f=0 でも薄く見えるよう下限 0.12）。
        f = max(min(frac, 1.0), 0.12)
        color = tuple(1.0 - (1.0 - c) * f for c in base)
        for idx in site.atom_indices:
            atoms.append(idx)
            colors[idx] = color
    return atoms, colors


def ionizable_highlight(
    sites: Iterable,
) -> Tuple[list, Dict[int, Tuple[float, float, float]]]:
    """pKa の IonizableSite 群から (原子リスト, 色マップ) を作る。

    depict は pka モジュールに依存しないよう、`sites` は `kind`("acid"/"base") と
    `atom_indices` を持つ任意オブジェクトを受け取るダックタイピングにしている。
    """
    atoms: list = []
    colors: Dict[int, Tuple[float, float, float]] = {}
    for site in sites:
        color = ACID_COLOR if site.kind == "acid" else BASE_COLOR
        for idx in site.atom_indices:
            atoms.append(idx)
            colors[idx] = color
    return atoms, colors
