"""化合物物性予測アプリ — エントリポイント。

    起動: streamlit run app.py

サイドバーで機能を選択する（st.navigation）。st.navigation は単一プロセスで
session_state を共有するため、機能を切り替えても入力内容（SMILES など）は失われない。

機能はすべて `chemapp.features.registry` に登録されており、本ファイルは
その登録内容から動的に navigation を組み立てるだけ。機能追加時に本ファイルの
変更は不要（拡張性のための設計）。
"""

from __future__ import annotations

import os
import sys

# src レイアウトのパッケージを import できるようにする（インストール不要で動かすため）。
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import streamlit as st

from chemapp.features.registry import get_features


def build_navigation():
    """レジストリの機能一覧から st.navigation 用のページ辞書を構築する。"""
    features = get_features()
    sections: dict[str, list] = {}
    for feat in features:
        page = st.Page(
            feat.render,
            title=feat.title,
            url_path=feat.key,
        )
        sections.setdefault(feat.section, []).append(page)
    return sections


def main() -> None:
    st.set_page_config(
        page_title="化合物物性予測",
        layout="wide",
    )

    with st.sidebar:
        st.title("化合物物性予測")
        st.caption("SMILES から物性・pKa・溶解度を推算")

    # section 名でグルーピングして表示（サイドバーに見出し付きで並ぶ）。
    nav = st.navigation(build_navigation())
    nav.run()


if __name__ == "__main__":
    main()
