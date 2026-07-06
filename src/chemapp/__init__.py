"""chemapp — 化合物の物性・pKa・溶解度を予測する Streamlit アプリのコアパッケージ。

構成:
    core/     : サイエンス層（RDKit ラッパー・物性・pKa・溶解度・描画）。Streamlit 非依存。
    features/ : 機能（ページ）層。1 機能 = 1 モジュール。registry に登録して追加する。
    ui/       : Streamlit 共通ウィジェット（分子入力など）。
"""

__version__ = "0.1.0"
