# Google Colab CUDA 環境ガイド (`SR-ULP` / `gray-ap`)

このディレクトリには、Apple Silicon (Metal/MPS) 向けに構築された `SR-ULP` の各手法・ベンチマークを **Google Colab の NVIDIA CUDA 環境（Triton / CUDA C++ / SM89+ FP8 Tensor Core）** 上で実行するためのセットアップスクリプトとノートブックが含まれています。

---

## ファイル構成

- [`SR_ULP_Colab_CUDA.ipynb`](./SR_ULP_Colab_CUDA.ipynb) — Google Colab 用の統合実行ノートブック（環境構築・全手法スモークテスト・各ベンチマーク・HTML レポート生成）
- [`setup_colab.sh`](./setup_colab.sh) — Colab のプリインストール済み CUDA PyTorch / Triton を壊さずに依存関係と `gray-ap` をセットアップ・検証するスクリプト

---

## クイックスタート（Google Colab）

1. Google Colab で [`colab/SR_ULP_Colab_CUDA.ipynb`](./SR_ULP_Colab_CUDA.ipynb) を開く（GitHub 連携またはノートブックアップロード）。
2. メニューから **「ランタイム」→「ランタイムのタイプを変更」→ ハードウェア アクセラレータ: GPU**（T4 / L4 / A100 / H100）を選択。
3. 先頭セルから順に実行し、`bash colab/setup_colab.sh` と全手法 CUDA スモークテストが通ることを確認してください。

ローカルまたは Colab ターミナルから直接セットアップする場合：

```bash
git clone https://github.com/mas2194/SR-ULP.git
cd SR-ULP
bash colab/setup_colab.sh
```

---

## GPU 別・実行可能ベンチマーク目安

| Colab GPU | VRAM | 推奨される実行対象 | 補足 |
|---|---:|---|---|
| **T4** | 15 GB | Route A / MNIST 系 / Beyond MNIST / Rigorous (`--profile quick`〜`standard`) / Pythia (~410M) / FineWeb-Edu (`--profile quick` の一部) | SM75: Triton カーネルで SR-ULP 実行（FP8 は一時 FP16 デクォント経由） |
| **L4** | 24 GB | 上記すべて + Rigorous `standard` + FineWeb-Edu (`--profile quick` 全般) | SM89 (Ada): ハードウェア FP8 Tensor Core (`torch._scaled_mm`) が自動有効化 |
| **A100** | 40 / 80 GB | 1B FineWeb-Edu (`--profile standard` / `long`) を含む全ベンチマーク | SM80: 高速 BF16/FP16 Triton カーネル、大容量 VRAM により 1B 比較が快適 |
| **H100** | 80 GB | 全ベンチマーク高速実行（FP8 Tensor Core + 大容量 VRAM） | SM90 (Hopper): 最速 FP8 Tensor Core + Triton |

---

## 技術的な補足（MPS → CUDA バックエンド対応）

- **`kernel_backend="auto"`**: CUDA デバイス上では自動的に Triton カーネル（`triton`）または CUDA C++ インライン拡張（`cuda`）を選択し、未対応 dtype（`bfloat16` / `float32` 等）や低ランク補助状態ありのバリアントではベクトル化 PyTorch フォールバックに安全に切り替わります。
- **注意**: Apple Silicon 専用の `AppleSiliconEnergyProfiler`（`libIOReport.dylib`）は macOS 以外ではエネルギー値を `0.0` として安全にフォールバックします（実行には影響しません）。
