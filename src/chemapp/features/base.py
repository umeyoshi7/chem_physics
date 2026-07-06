"""機能（ページ）の共通定義。

各機能モジュールはこの `Feature` を 1 つ作って公開する。
`render` は引数なしの関数で、Streamlit ウィジェットを描画する責務を持つ。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Feature:
    """1 つの機能ページのメタデータと描画関数。

    key     : 一意の識別子（session_state の名前空間などに使用）
    title   : サイドバー / ページ見出しに出す名称
    render  : ページ本体を描画する関数
    section : サイドバーでのグループ名
    order   : グループ内の並び順（小さいほど上）
    """

    key: str
    title: str
    render: Callable[[], None]
    section: str = "機能"
    order: int = 100
