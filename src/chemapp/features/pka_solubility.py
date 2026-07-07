"""機能: pKa 予測 & イオン化状態。

1. SMILES から解離基を検出し pKa を推算（構造上に酸=赤/塩基=青でハイライト）。
2. 指定 pH での各部位のイオン化状態（どこが・何 % イオン化しているか）を表示。
3. 化学種（電荷状態）分布曲線と、塩形の目安を描く。
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from chemapp.core.depict import ionizable_highlight, ionization_state_highlight
from chemapp.core.pka import ACID, predict_pka
from chemapp.core.solubility import (
    dominant_species_regions,
    ionized_fraction,
    net_charge_at,
    site_ionization_curves,
    species_distribution,
)
from chemapp.features.base import Feature
from chemapp.ui.widgets import molecule_input, show_structure

# このページ専用の session_state キー（機能ごとに名前空間を分ける）。
_PH_KEY = "pka_sol_ph"


def render() -> None:
    st.title("pKa 予測 & イオン化状態")
    st.caption("解離基から pKa を推算し、pH ごとのイオン化状態と化学種分布を表示します。")

    mol = molecule_input()
    if not mol.ok:
        st.info("有効な SMILES を入力すると pKa が計算されます。")
        return

    pka = predict_pka(mol.mol)
    _init_state()

    # --- 構造 + pKa 一覧（横並び）------------------------------------------
    left, right = st.columns([1, 1])
    with left:
        st.subheader("構造式（解離基ハイライト）")
        atoms, colors = ionizable_highlight(pka.sites)
        show_structure(mol, highlight_atoms=atoms, highlight_colors=colors)
        st.caption("赤 = 酸性部位 / 青 = 塩基性部位")

    with right:
        st.subheader("pKa 推算結果")
        st.metric("酸塩基分類", pka.classify())
        if pka.is_ionizable:
            df = pd.DataFrame(
                [
                    {
                        "官能基": s.group,
                        "種別": s.kind_ja,
                        "pKa": f"{s.pka:.1f}",
                        "補正": s.note or "—",
                    }
                    for s in pka.sites
                ]
            )
            st.dataframe(df, hide_index=True, width="stretch")
        else:
            st.info("解離基が検出されませんでした（中性）。")

    st.warning(
        "pKa は官能基の代表値に置換基効果の経験的補正を加えた**概算**です"
        "（立体効果・複雑な分子内相互作用は未考慮）。"
        " 厳密な用途では実測 pKa の使用を推奨します。"
    )

    if not pka.is_ionizable:
        return

    st.divider()

    # --- イオン化状態ビューア（縦並び）------------------------------------
    st.subheader("イオン化状態（pH を指定して確認）")
    st.caption("スライダーの pH で「どの部位が・どのくらい」イオン化しているかを表示します。")
    ph_sel = st.slider("pH", 0.0, 14.0, step=0.1, key=_PH_KEY)

    v_left, v_right = st.columns([1, 1])
    with v_left:
        atoms, colors = ionization_state_highlight(
            pka.sites, [ionized_fraction(s, ph_sel) for s in pka.sites]
        )
        show_structure(mol, highlight_atoms=atoms, highlight_colors=colors)
        st.caption("色の濃さ = イオン化の割合（赤 = 解離した酸 A⁻ / 青 = プロトン化した塩基 BH⁺）")

    with v_right:
        z = net_charge_at(pka, ph_sel)
        st.metric(f"pH {ph_sel:.1f} での平均正味電荷", f"{z:+.2f}")
        rows = []
        for s in pka.sites:
            f = ionized_fraction(s, ph_sel)
            if s.kind == ACID:
                state = f"{f * 100:.0f}% 解離 → A⁻（負電荷）"
            else:
                state = f"{f * 100:.0f}% プロトン化 → BH⁺（正電荷）"
            rows.append(
                {"官能基": s.group, "pKa": f"{s.pka:.1f}", f"pH {ph_sel:.1f} での状態": state}
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # 部位ごとのイオン化率曲線（どの官能基がどの pH 域でイオン化するか）。
    ph_axis, ion_curves = site_ionization_curves(pka)
    _plot_site_ionization(ph_axis, ion_curves, ph_sel)

    st.divider()

    # --- 化学種（電荷状態）分布 -------------------------------------------
    st.subheader("化学種（電荷状態）分布")
    st.caption(
        "全解離基を独立とみなし、正味電荷ごと（… +2 / +1 / 0 / −1 …）の存在割合を"
        "計算しています。多段プロトン化（2塩酸塩 ⇄ 1塩酸塩など）が反映されます。"
    )
    ph_axis2, curves = species_distribution(pka)
    _plot_species(ph_axis2, curves, ph_sel)

    # 優勢な電荷状態が切り替わる pH 域と、対応する塩形の目安。
    regions = dominant_species_regions(ph_axis2, curves)
    if regions:
        st.markdown("**優勢な化学種と塩形の目安**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "pH 範囲": f"{r.ph_lo:.1f} – {r.ph_hi:.1f}",
                        "優勢な化学種": r.label,
                        "塩形の目安": r.salt_hint,
                    }
                    for r in regions
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "塩形はあくまで**電荷状態からの目安**です。実際の塩形成は対イオン・"
            "溶媒・結晶化条件に依存します。"
        )

    with st.expander("計算式について（Henderson-Hasselbalch）"):
        st.markdown(
            "イオン化率: 酸 $f_{A^-} = 1/(1+10^{\\,pKa-pH})$、"
            "塩基 $f_{BH^+} = 1/(1+10^{\\,pH-pKa})$  \n\n"
            "電荷状態分布: 各解離基のイオン化を独立な確率事象とみなし、"
            "「塩基 $n_b$ 個がプロトン化 × 酸 $n_a$ 個が解離」の確率を畳み込みで求め、"
            "正味電荷 $z = n_b - n_a$ ごとに集計しています。"
        )


def _init_state() -> None:
    st.session_state.setdefault(_PH_KEY, 7.0)


def _ph_rule(ph_sel: float) -> alt.Chart:
    """選択中の pH を示す縦の破線。"""
    return (
        alt.Chart(pd.DataFrame({"pH": [ph_sel]}))
        .mark_rule(color="#888888", strokeDash=[4, 4])
        .encode(x="pH:Q")
    )


def _plot_site_ionization(ph_axis, curves, ph_sel: float) -> None:
    rows = []
    for c in curves:
        for p, f in zip(ph_axis, c.fraction):
            rows.append({"pH": p, "部位": c.label, "イオン化率": f})
    df = pd.DataFrame(rows)

    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("pH:Q", title="pH", scale=alt.Scale(domain=[0, 14])),
            y=alt.Y("イオン化率:Q", title="イオン化率", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("部位:N", title="解離部位", legend=alt.Legend(orient="bottom", direction="vertical")),
            tooltip=[
                "部位:N",
                alt.Tooltip("pH:Q", format=".1f"),
                alt.Tooltip("イオン化率:Q", format=".0%"),
            ],
        )
    )
    st.altair_chart((lines + _ph_rule(ph_sel)).properties(height=280), width="stretch")
    st.caption("各解離部位のイオン化率（0 = 中性、1 = 完全イオン化）。破線は上で選択した pH。")


def _plot_species(ph_axis, curves, ph_sel: float) -> None:
    rows = []
    for curve in curves:
        for p, f in zip(ph_axis, curve.fraction):
            rows.append({"pH": p, "化学種": curve.label, "存在割合": f})
    df = pd.DataFrame(rows)
    order = [c.label for c in curves]  # 電荷の大きい順（+2 → +1 → 0 → −1 …）

    chart = (
        alt.Chart(df)
        .mark_area(opacity=0.55)
        .encode(
            x=alt.X("pH:Q", title="pH", scale=alt.Scale(domain=[0, 14])),
            y=alt.Y("存在割合:Q", title="モル分率", stack="normalize"),
            color=alt.Color(
                "化学種:N", title="化学種", sort=order,
                legend=alt.Legend(orient="bottom", direction="vertical"),
            ),
            order=alt.Order("color_化学種_sort_index:Q"),
            tooltip=["化学種:N", alt.Tooltip("pH:Q", format=".1f"), alt.Tooltip("存在割合:Q", format=".2f")],
        )
        .properties(height=300)
    )
    st.altair_chart((chart + _ph_rule(ph_sel)).properties(height=300), width="stretch")
    st.caption("各 pH における電荷状態ごとのモル分率。破線は上で選択した pH。")


FEATURE = Feature(
    key="pka_solubility",
    title="pKa・イオン化",
    render=render,
    section="予測",
    order=20,
)
