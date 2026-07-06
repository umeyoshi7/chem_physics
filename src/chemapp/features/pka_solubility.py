"""機能: pKa 予測 & pH-溶解度プロファイル。

晶析プロセス設計での溶解度推算を主目的とする。
1. SMILES から解離基を検出し pKa を推算（構造上に酸=赤/塩基=青でハイライト）。
2. 指定 pH での各部位のイオン化状態（どこが・何 % イオン化しているか）を表示。
3. 真の溶解度 S0（ESOL による自動推算値を既定）から pH-溶解度曲線を描く。
4. 化学種（イオン化）分布曲線を描く。
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from chemapp.core.depict import ionizable_highlight, ionization_state_highlight
from chemapp.core.pka import ACID, predict_pka
from chemapp.core.properties import estimate_intrinsic_solubility_mg_ml
from chemapp.core.solubility import (
    compute_profile,
    ionized_fraction,
    net_charge_at,
    site_ionization_curves,
    species_distribution,
)
from chemapp.features.base import Feature
from chemapp.ui.widgets import molecule_input, show_structure

# このページ専用の session_state キー（機能ごとに名前空間を分ける）。
_S0_KEY = "pka_sol_s0"
_UNIT_KEY = "pka_sol_unit"
_ALLGROUPS_KEY = "pka_sol_allgroups"
_PH_KEY = "pka_sol_ph"
_LAST_SMILES_KEY = "pka_sol_last_smiles"


def render() -> None:
    st.title("pKa 予測 & 溶解度プロファイル")
    st.caption("解離基から pKa を推算し、晶析設計に使う pH-溶解度プロファイルを描画します。")

    mol = molecule_input()
    if not mol.ok:
        st.info("有効な SMILES を入力すると pKa と溶解度が計算されます。")
        return

    pka = predict_pka(mol.mol)

    # 分子が変わったら S0 の既定値を ESOL 推算で更新する。
    # （number_input 生成前なので session_state を書き換えてよい）
    _init_state()
    canon = mol.canonical_smiles
    if st.session_state[_LAST_SMILES_KEY] != canon:
        st.session_state[_LAST_SMILES_KEY] = canon
        est = estimate_intrinsic_solubility_mg_ml(mol.mol)
        st.session_state[_S0_KEY] = max(round(est, 4), 1e-6)

    # --- 構造 + pKa 一覧 ---------------------------------------------------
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
            st.info("解離基が検出されませんでした（中性）。溶解度は pH に依存しません。")

    st.warning(
        "pKa は官能基の代表値に置換基効果の経験的補正を加えた**概算**です"
        "（立体効果・複雑な分子内相互作用は未考慮）。"
        " 厳密な晶析設計では実測 pKa の使用を推奨します。"
    )

    if not pka.is_ionizable:
        return

    st.divider()

    # --- イオン化状態ビューア ----------------------------------------------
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

    # --- 溶解度の入力 -----------------------------------------------------
    st.subheader("pH-溶解度プロファイル（晶析設計）")
    c1, c2, c3 = st.columns([2, 1, 2])
    with c1:
        st.number_input(
            "真の溶解度 S₀（中性種の溶解度）",
            min_value=1e-6,
            step=0.1,
            format="%.4f",
            key=_S0_KEY,
            help="既定値は ESOL 法による推算値（mg/mL 基準）。実測値があれば上書きしてください。",
        )
        st.caption("既定値は ESOL 推算。実測 S₀ があれば必ず置き換えてください。")
    with c2:
        st.selectbox("単位", ["mg/mL", "g/L", "mol/L", "µg/mL"], key=_UNIT_KEY)
    with c3:
        st.checkbox(
            "全解離基を考慮（既定は代表酸・代表塩基のみ）",
            key=_ALLGROUPS_KEY,
            help="off の場合、最も強い酸と塩基のみで近似します（晶析設計での慣例）。",
        )

    s0 = st.session_state[_S0_KEY]
    unit = st.session_state[_UNIT_KEY]
    use_strongest = not st.session_state[_ALLGROUPS_KEY]

    profile = compute_profile(s0, pka, unit=unit, use_strongest_only=use_strongest)

    # 溶解度が最小 = 最も析出しやすい pH。
    ph_min, s_min = profile.min_point()
    m1, m2, m3 = st.columns(3)
    m1.metric("最小溶解度の pH", f"{ph_min:.1f}", help="晶析（析出）に有利な pH の目安")
    m2.metric("そのときの溶解度", f"{s_min:.4g} {unit}")
    s_at7 = profile.solubility_at(7.0)
    m3.metric("pH 7 での溶解度", f"{s_at7:.4g} {unit}")

    _plot_solubility(profile, unit)

    st.divider()
    st.subheader("化学種（イオン化）分布")
    st.caption("凡例に「どの官能基のイオン化か」を表示しています。")
    ph_axis2, curves = species_distribution(pka, use_strongest_only=use_strongest)
    _plot_species(ph_axis2, curves, ph_sel)

    with st.expander("計算式について（Henderson-Hasselbalch）"):
        st.markdown(
            "一塩基酸: $S(pH) = S_0\\,(1 + 10^{\\,pH - pKa})$  \n"
            "一酸塩基: $S(pH) = S_0\\,(1 + 10^{\\,pKa - pH})$  \n"
            "両性: $S(pH) = S_0\\,(1 + 10^{\\,pH - pKa_a} + 10^{\\,pKa_b - pH})$  \n\n"
            "$S_0$ は中性種の固有溶解度。イオン種は十分溶けるとする近似で、"
            "共通イオン効果・塩析出領域は含みません。  \n"
            "イオン化率: 酸 $f_{A^-} = 1/(1+10^{\\,pKa-pH})$、"
            "塩基 $f_{BH^+} = 1/(1+10^{\\,pH-pKa})$"
        )


def _init_state() -> None:
    st.session_state.setdefault(_S0_KEY, 0.5)
    st.session_state.setdefault(_UNIT_KEY, "mg/mL")
    st.session_state.setdefault(_ALLGROUPS_KEY, False)
    st.session_state.setdefault(_PH_KEY, 7.0)
    st.session_state.setdefault(_LAST_SMILES_KEY, "")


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


def _plot_solubility(profile, unit: str) -> None:
    df = pd.DataFrame({"pH": profile.ph, "溶解度": profile.solubility})
    ph_min, s_min = profile.min_point()

    line = (
        alt.Chart(df)
        .mark_line(color="#2b8cbe", strokeWidth=2.5)
        .encode(
            x=alt.X("pH:Q", title="pH", scale=alt.Scale(domain=[0, 14])),
            y=alt.Y("溶解度:Q", title=f"総溶解度 S ({unit})", scale=alt.Scale(type="log")),
            tooltip=[alt.Tooltip("pH:Q", format=".1f"), alt.Tooltip("溶解度:Q", format=".4g")],
        )
    )
    marker = (
        alt.Chart(pd.DataFrame({"pH": [ph_min], "溶解度": [s_min]}))
        .mark_point(color="#d7301f", size=90, filled=True)
        .encode(x="pH:Q", y="溶解度:Q")
    )
    st.altair_chart((line + marker).properties(height=320), width="stretch")
    st.caption("赤い点 = 溶解度が最小の点（最も析出しやすい pH）。縦軸は対数。")


def _plot_species(ph_axis, curves, ph_sel: float) -> None:
    rows = []
    for curve in curves:
        for p, f in zip(ph_axis, curve.fraction):
            rows.append({"pH": p, "化学種": curve.label, "存在割合": f})
    df = pd.DataFrame(rows)

    chart = (
        alt.Chart(df)
        .mark_area(opacity=0.55)
        .encode(
            x=alt.X("pH:Q", title="pH", scale=alt.Scale(domain=[0, 14])),
            y=alt.Y("存在割合:Q", title="モル分率", stack="normalize"),
            color=alt.Color(
                "化学種:N", title="化学種",
                legend=alt.Legend(orient="bottom", direction="vertical"),
            ),
            tooltip=["化学種:N", alt.Tooltip("pH:Q", format=".1f"), alt.Tooltip("存在割合:Q", format=".2f")],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")
    st.caption("各 pH における中性種・イオン種のモル分率。凡例にイオン化する官能基名を明記。")


FEATURE = Feature(
    key="pka_solubility",
    title="pKa・溶解度",
    render=render,
    section="予測",
    order=20,
)
