"""機能: このアプリについて（概要・拡張方法）。"""

from __future__ import annotations

import streamlit as st

from chemapp.features.base import Feature


def render() -> None:
    st.title("このアプリについて")
    st.markdown(
        """
**化合物物性予測アプリ** — SMILES から物性・pKa・溶解度を推算し、
晶析プロセス設計を支援します。

### 搭載機能
- **物性予測**: MW / LogP / LogD(pH7.4) / LogS(ESOL) / TPSA / HBD / HBA /
  回転結合 / Lipinski Ro5 など
- **pKa・溶解度**: 解離基検出と pKa 推算（置換基効果の経験的補正つき）、
  指定 pH でのイオン化状態表示、Henderson-Hasselbalch による
  pH-溶解度プロファイルと化学種分布

### 予測の位置づけ（免責）
物性・pKa はいずれも構造からの**推算値**です。pKa は官能基の代表値に
置換基効果（α-ハロゲン、環上 NO2、β-カルボニルなど）の経験的補正を加えた
簡易推算であり、厳密な設計には実測値の使用を推奨します。

### 新しい機能の追加方法（拡張性）
1. `src/chemapp/features/<新機能>.py` を作成し、`render()` と `FEATURE = Feature(...)` を定義。
2. `src/chemapp/features/registry.py` の `FEATURES` に 1 行追加。

これだけでサイドバー（`st.navigation`）に自動で表示されます。
サイエンス計算は `src/chemapp/core/` に置き、UI から分離してください。
        """
    )


FEATURE = Feature(
    key="about",
    title="このアプリについて",
    render=render,
    section="情報",
    order=90,
)
