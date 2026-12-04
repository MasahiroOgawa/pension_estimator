# pension_estimator

日本の老齢年金を何歳から受け取ると受給総額が最大になるかを、死亡年齢ごとに計算して図にする。

- 図1：横軸 = 死亡年齢、縦軸 = 最も得な受給開始年齢
- 図2：横軸 = 死亡年齢、縦軸 = その開始年齢での受給総額

数式と解説は `doc/index.html`（テンプレート）から生成されるページにある。`main` に push すると GitHub Actions がビルドして GitHub Pages に公開する。

## ビルド

```sh
make         # uv で依存を入れ、計算・作図して build/site/index.html を生成
make test
make serve   # http://localhost:8000 で確認
make clean
```

必要なもの：`uv`、`make`、日本語フォント（既定は IPAex ゴシック。`config/default.toml` の `plot.font_family`）。

## 構成

| パス | 内容 |
|---|---|
| `config/default.toml` | 唯一の設定（年金額・増減率・開始年齢の範囲・出力先）。プログラムの引数はこのパスのみ |
| `src/pension_estimator/model.py` | 増減率・受給総額・最適開始年齢・損益分岐・解析解 |
| `src/pension_estimator/plot.py` | 図（SVG と PNG） |
| `src/pension_estimator/main.py` | 計算し、図と数値をテンプレートに差し込んでサイトを生成 |
| `doc/index.html` | 解説ページのテンプレート。`{{名前}}` は計算値で置換される |
| `tests/` | 解析解と全探索の一致、損益分岐年齢などの検証 |
| `.github/workflows/pages.yml` | GitHub Pages への公開 |

## GitHub Pages の有効化

リポジトリの Settings → Pages → Source を「GitHub Actions」にする。
