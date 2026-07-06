"""機能レジストリ — アプリに載せる機能の一覧。

★ 機能を追加するにはここに 1 行加えるだけ ★
    1. features/<新機能>.py を作り FEATURE を定義
    2. 下の import と FEATURES への追加を行う

app.py はこの `get_features()` の戻り値だけを見てサイドバー（st.navigation）を
組み立てるため、app.py 本体を触らずに機能を増減できる。
"""

from __future__ import annotations

from typing import List

from chemapp.features import about, pka_solubility, property_predictor
from chemapp.features.base import Feature

# ここに登録された順序・section・order で navigation が構築される。
FEATURES: List[Feature] = [
    property_predictor.FEATURE,
    pka_solubility.FEATURE,
    about.FEATURE,
]


def get_features() -> List[Feature]:
    """section ごと・order 順に整列した機能一覧を返す。"""
    return sorted(FEATURES, key=lambda f: (f.section, f.order, f.title))
