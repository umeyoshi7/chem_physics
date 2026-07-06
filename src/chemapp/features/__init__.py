"""features — 機能（ページ）層。

1 機能 = 1 モジュール。各モジュールは `Feature` を 1 つ公開し、
`registry.py` の `FEATURES` に登録する。app.py はこの登録内容だけを見て
st.navigation を構築するため、機能追加は「モジュール作成 + 1 行登録」で完結する。
"""
