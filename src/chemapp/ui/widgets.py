"""共通ウィジェット。

分子入力は複数の機能ページで使い回すため、入力値を session_state の
共有キー(`SHARED_SMILES_KEY`)に保存する。これにより「物性予測」ページで
入力した SMILES が「pKa・溶解度」ページに切り替えても保持される
（st.navigation は単一プロセスで session_state を共有するため）。
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

from chemapp.core.depict import mol_to_svg
from chemapp.core.molecule import Molecule

# 全機能で共有する SMILES 入力のキー。
SHARED_SMILES_KEY = "shared_smiles"
# サンプル選択 selectbox のキー。
SAMPLE_SELECT_KEY = "shared_smiles_sample"

# 動作確認・デモ用のサンプル。
SAMPLE_MOLECULES = {
    "アセトアミノフェン (弱酸/フェノール)": "CC(=O)Nc1ccc(O)cc1",
    "サリチル酸 (両性寄り/カルボン酸+フェノール)": "OC(=O)c1ccccc1O",
    "安息香酸 (酸)": "OC(=O)c1ccccc1",
    "4-ニトロフェノール (酸/置換基補正の例)": "Oc1ccc(cc1)[N+](=O)[O-]",
    "アニリン (弱塩基)": "Nc1ccccc1",
    "リドカイン (塩基/アミン)": "CCN(CC)CC(=O)Nc1c(C)cccc1C",
    "イブプロフェン (酸)": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "グリシン (両性/アミノ酸)": "NCC(=O)O",
    "カフェイン (中性)": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
}


def _ensure_default() -> None:
    if SHARED_SMILES_KEY not in st.session_state:
        st.session_state[SHARED_SMILES_KEY] = "CC(=O)Nc1ccc(O)cc1"


def _on_sample_change() -> None:
    """サンプル選択時のコールバック。

    コールバックは rerun 時の各ウィジェット生成より前に実行されるため、
    ここでなら text_input のキー(SHARED_SMILES_KEY)に安全に代入できる
    （生成後に session_state を書き換えると StreamlitAPIException になる）。
    """
    sample = st.session_state.get(SAMPLE_SELECT_KEY)
    if sample in SAMPLE_MOLECULES:
        st.session_state[SHARED_SMILES_KEY] = SAMPLE_MOLECULES[sample]


def molecule_input(label: str = "SMILES を入力") -> Molecule:
    """共有 SMILES 入力ウィジェットを描画し、パース済み Molecule を返す。

    入力値は session_state に保存され、ページ切り替え後も保持される。
    """
    _ensure_default()

    with st.container(border=True):
        st.markdown("#### 化合物の入力")
        cols = st.columns([3, 2])
        with cols[0]:
            st.text_input(
                label,
                key=SHARED_SMILES_KEY,
                help="例: アセトアミノフェン = CC(=O)Nc1ccc(O)cc1",
            )
        with cols[1]:
            # 選択は on_change コールバックで共有キーへ反映する。
            # （text_input 生成後の直接代入は禁止されているため）
            st.selectbox(
                "サンプルから選択",
                ["（選択して読み込み）", *SAMPLE_MOLECULES.keys()],
                index=0,
                key=SAMPLE_SELECT_KEY,
                on_change=_on_sample_change,
            )

        mol = Molecule.parse(st.session_state[SHARED_SMILES_KEY])
        if not mol.ok:
            st.error(mol.error)
    return mol


def show_structure(
    mol: Molecule,
    highlight_atoms=None,
    highlight_colors=None,
    width: int = 420,
    height: int = 300,
    caption: Optional[str] = None,
) -> None:
    """構造式を SVG で表示する。"""
    if not mol.ok:
        return
    svg = mol_to_svg(
        mol.mol,
        width=width,
        height=height,
        highlight_atoms=highlight_atoms,
        highlight_colors=highlight_colors,
    )
    st.image(svg, caption=caption)
    st.caption(f"正準 SMILES: `{mol.canonical_smiles}`")
