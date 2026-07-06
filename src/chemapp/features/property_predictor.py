"""機能: 物性予測。

SMILES から RDKit で物理化学的性質を計算し、構造式とともに表示する。
参照ソフト(ACD/Percepta)の「構造・名前・SMILES から分子特性を予測」に相当。
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chemapp.core.properties import calculate_properties, lipinski_rule_of_five
from chemapp.features.base import Feature
from chemapp.ui.widgets import molecule_input, show_structure


def render() -> None:
    st.title("物性予測")
    st.caption("SMILES から物理化学的性質（PhysChem プロパティ）を計算します。")

    mol = molecule_input()
    if not mol.ok:
        st.info("有効な SMILES を入力すると物性が計算されます。")
        return

    left, right = st.columns([1, 1])
    with left:
        st.subheader("構造式")
        show_structure(mol)

    with right:
        st.subheader("物性一覧")
        props = calculate_properties(mol.mol)
        df = pd.DataFrame(
            [
                {"物性": p.name, "値": p.display, "単位": p.unit, "説明": p.description}
                for p in props
            ]
        )
        st.dataframe(df, hide_index=True, width="stretch")

    st.divider()
    st.subheader("経口吸収の目安 — Lipinski のルールオブファイブ")
    ro5 = lipinski_rule_of_five(mol.mol)
    if ro5.passes:
        st.success("Ro5 を満たします（違反 1 個以下）。")
    else:
        st.warning("Ro5 違反が複数あります。")
    if ro5.violations:
        st.write("違反項目: " + " / ".join(ro5.violations))
    else:
        st.write("違反項目: なし")

    with st.expander("この物性値について"):
        st.markdown(
            "- LogP・MR は RDKit の Crippen 法による**計算値**です。\n"
            "- LogD (pH 7.4) は LogP に pKa 推算値によるイオン化補正を加えた値です。\n"
            "- LogS・推算水溶解度は Delaney の ESOL 法による推算です。\n"
            "- TPSA は Ertl の寄与法によるトポロジカル極性表面積です。\n"
            "- 実測値ではなく構造からの推算である点にご留意ください。"
        )


FEATURE = Feature(
    key="property_predictor",
    title="物性予測",
    render=render,
    section="予測",
    order=10,
)
