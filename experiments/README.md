# Experiments & Reproducibility Scripts

このディレクトリには、論文（[`README.md`](../README.md)）のすべての実験・アブレーション・速度/メモリ計測・HTML レポート生成スクリプトが格納されています。
ライブラリ本体（[`src/gray_ap/`](../src/gray_ap)）とは分離されており、`pip install` 時にはパッケージに含まれません。

---

## 1. 主要ベンチマーク（Route A: Zero-State In-Place SR-ULP & Fused Metal Kernels）

| スクリプト | 役割 | 出力先 |
|---|---|---|
| [`benchmark_route_a.py`](./benchmark_route_a.py) | Route A（FP8 / FP16 In-Place SR-ULP + 融合 Metal カーネル + 1-bit 活性化キャッシュ）と BP（SGD / AdamW / DFA）の精度・メモリ・スループット一括検証 | [`results/route_a_results.json`](../results/route_a_results.json) |
| [`generate_route_a_report.py`](./generate_route_a_report.py) | `route_a_results.json` から論文用のインタラクティブ HTML ダッシュボードを生成 | [`results/route_a_report.html`](../results/route_a_report.html) |

```bash
uv run python experiments/benchmark_route_a.py
uv run python experiments/generate_route_a_report.py
```

---

## 2. 系統別の基礎実験・アブレーションスクリプト群

| カテゴリ | 学習スクリプト | レポート生成スクリプト | 検証内容 |
|---|---|---|---|
| **IEEE-754 直接ビット / Ordered-ULP** | [`train_mnist_float_ap.py`](./train_mnist_float_ap.py) | [`generate_float_ap_report.py`](./generate_float_ap_report.py) | `FP8` / `FP16` / `BF16` / `FP32` における生ビット反転の指数部爆発の証明と Ordered-ULP による解決 |
| **Bit-Packed 冗長 Popcount** | [`train_mnist_packed_ap.py`](./train_mnist_packed_ap.py) | [`generate_packed_ap_report.py`](./generate_packed_ap_report.py) | `uint8` / `uint16` / `uint32` / `int64` ビットパック + ハードウェア popcount による 1 Byte/param 学習 |
| **純 Boolean ビット反転** | [`train_mnist_bool_ap.py`](./train_mnist_bool_ap.py)<br>[`train_mnist_bool_solutions.py`](./train_mnist_bool_solutions.py) | [`generate_bool_ap_report.py`](./generate_bool_ap_report.py)<br>[`generate_bool_solutions_report.py`](./generate_bool_solutions_report.py) | `torch.bool` 1〜16-bit の MSB 暴走問題の解析と 3 つの解決策（指数慣性・冗長温度計・符号絶対値） |
| **倍精度 (`float64`) Gray-AP** | [`train_mnist_double.py`](./train_mnist_double.py) | [`generate_double_report.py`](./generate_double_report.py) | 53-bit / 64-bit 固定小数点反射境界と IEEE-754 `float64` 全 64-bit Gray 符号の比較 |
| **初期 Gray-AP ベースライン** | [`train_mnist.py`](./train_mnist.py) | [`generate_report.py`](./generate_report.py) | 2〜8-bit Gray-coded offset-binary AP と Group / Sparse-AP / DFA フィードバックの比較 |
