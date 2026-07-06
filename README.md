# 化合物物性予測アプリ

SMILES から化合物の**物性・pKa・pH-溶解度プロファイル**を推算する Streamlit アプリ。
晶析プロセス設計時の溶解度推算を主目的とする。参照: ACD/Percepta Suite（catalog.pdf p.29）。

## 機能
| 機能 | 内容 |
|------|------|
| 物性予測 | MW / 精密質量 / LogP / LogD(pH7.4) / LogS(ESOL) / 推算水溶解度 S₀ / TPSA / HBD / HBA / 回転結合 / 環数 / Fsp3 / MR、Lipinski Ro5 |
| pKa・溶解度 | 解離基検出と pKa 推算（置換基効果の経験的補正つき・構造ハイライト）、pH 指定でのイオン化状態表示、Henderson-Hasselbalch による pH-溶解度曲線、化学種分布 |

pKa は官能基の代表値に、α-ハロゲン・環上 NO₂/ハロゲン・β-カルボニルなどの
置換基補正を加えて推算する（実測 19 化合物での平均誤差 約 0.1）。
pH スライダーで「どの部位が・どのくらいイオン化しているか」を構造上の濃淡と表で確認できる。

サイドバー（`st.navigation`）で機能を切り替え。単一プロセスで `session_state` を共有するため、
機能を切り替えても入力（SMILES など）は保持される。

## セットアップと起動
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## ファイル構造（拡張性重視）
```
app.py                       エントリポイント（st.navigation を動的構築。機能追加時に変更不要）
src/chemapp/
├── core/                    サイエンス層（Streamlit 非依存 / 再利用・テスト可能）
│   ├── molecule.py          SMILES パース（Molecule ラッパー）
│   ├── properties.py        物性計算（_DESCRIPTORS に追記で物性追加）
│   ├── pka.py               pKa 推算（SMARTS + 置換基補正 / PKaPredictor で実装差し替え可能）
│   ├── solubility.py        Henderson-Hasselbalch 溶解度・イオン化率・化学種分布
│   └── depict.py            構造式 SVG 描画・解離基/イオン化状態ハイライト
├── features/                機能（ページ）層。1 機能 = 1 モジュール
│   ├── base.py              Feature 定義
│   ├── registry.py          ★ 機能の登録先（ここに 1 行追加で機能追加）
│   ├── property_predictor.py
│   ├── pka_solubility.py
│   └── about.py
└── ui/
    └── widgets.py           共通ウィジェット（共有 SMILES 入力・構造表示）
```

## 新しい機能の追加
1. `src/chemapp/features/<新機能>.py` に `render()` と `FEATURE = Feature(...)` を定義。
2. `src/chemapp/features/registry.py` の `FEATURES` に追加。

計算ロジックは `core/` に置き、UI と分離すること。

## 免責
物性・pKa はいずれも構造からの**推算値**。pKa は官能基の代表値に置換基補正を加えた
簡易推算で、立体効果や複雑な分子内相互作用は未考慮のため、厳密な晶析設計では
実測 pKa の使用を推奨。高精度化は `core/pka.py` の `PKaPredictor` 実装を
ML / 商用 API に差し替えることで対応可能。
