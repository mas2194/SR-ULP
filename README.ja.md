# SR-ULP: Ordered-ULP Stochastic Rounding for Zero-State and Subspace-Adaptive Low-Precision Training
## 順序整数空間における不偏確率的 ULP 丸め（SR-ULP）：表現トリレンマの理論から 1B LLM の 1 Byte/Param 省メモリ学習まで

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](./pyproject.toml)
[![Backends: Metal | Triton | CUDA | C99](https://img.shields.io/badge/Backends-Apple%20Metal%20%7C%20Triton%203.8%2B%20%7C%20CUDA%20FP8%20%7C%20C99-success.svg)](./src/gray_ap/kernels)
[![Tests: 631 Passed](https://img.shields.io/badge/Unit%20Tests-631%20collected-brightgreen.svg)](./tests)

[English (Default)](./README.md) | **日本語 (Japanese)**

---

## ハイライト（Key Results at a Glance）

- **基礎理論（表現トリレンマと順序整数全単射）**：純粋ビット独立反転において「ビット独立単調性・ハミング距離 1・指数表現容量（$2^B$）」が $B \ge 2$ で同時成立しない**表現トリレンマ**を証明。これを打破するため、IEEE-754 / FP8（`float8_e4m3fn`, `float16`, `bfloat16`, `float32`）と順序付き符号付き整数の**分岐なし自己逆ビット全単射 $\Phi$** を用いた **In-Place Ordered-ULP Stochastic Rounding（SR-ULP）** を定式化し、FP32 マスタ重み 0 B のまま厳密な不偏期待値更新 $\mathbb{E}[\Delta W] = \Delta W_{\mathrm{tgt}}$（1.01B モデル実測で $\cos(\mathbb{E}[\Delta W_{\mathrm{post}}], \Delta W_{\mathrm{pre}}) = 1.000000$）を実現。
- **1.01B LLM 事前学習（FineWeb-Edu, `Pythia-1B`）での精度・メモリ・速度パレート更新**：
  - **Zero-State モード（`SR-ULP FP8`）**：オプティマイザ状態 **0 B**・勾配バッファ **0 B**・定常メモリ **965〜969 MB（1.0005 Bytes/param、`BP + AdamW FP16` 比 1/8.0）** で動作し、NVIDIA L4（SM89 FP8 Tensor Core + Triton）上で `BP + AdamW FP16` を上回るスループット（**3,155〜4,399 tok/s** vs **3,025〜3,169 tok/s**）を達成。
  - **低ランク適応融合モード（`4-Pillar SR-ULP + APOLLO / Sketch-APOLLO`）**：1 Byte/param の `FP8Linear` / `FP8Embedding` 重みと低ランク部分空間モーメントを融合。300 step（307.2K tokens）比較において、`SR-ULP + APOLLO (FP8)` は **2,641 MB**（`BF16-SR` モーメント版は **1,819 MB = 1.87 B/param**）で Test PPL **977.4（L4）/ 981.7（M5）** に到達し、`BP + AdamW FP16`（Test PPL **1,422.4** / **7,727 MB**、メモリ **最大 1/4.26**）および `BP + APOLLO FP16`（Test PPL **994.9** / **5,551 MB**、メモリ **最大 1/3.06**）の双方を精度・メモリともに凌駕。さらに全 2D 層ランク 32 スケッチ版 `Sketch-APOLLO (FP8)` はわずか **995 MB（1.026 B/param、追加状態 24.2 MB）** で `BP + AdamW FP16` と `ECO FP8`（4,843 MB）を上回る Test PPL **1,270.9** を達成。
- **オンデバイス OOM 壁の突破（MLP 87.15M & Pythia 14M→410M）**：
  - 87.15M MLP のハード RAM 制限テストにおいて、全 BP / FP8-STE 手法が 360〜1,200 MB 以下で OOM となる中、`Metal FP8 SR-ULP` は **79.2 MB（120 MB 上限下）** で学習完走。
  - 1.5 GB / 3.5 GB メモリ上限下の LLM スケーリングにおいて、`BP + AdamW`（Activation Checkpointing 含む）が `Pythia-70M` で頭打ちになるのに対し、`SR-ULP` は **5.8 倍大きい `Pythia-410M`（総学習メモリ 389.7 MB）** を学習可能。
- **マルチバックエンド融合カーネル（Apple Silicon Metal / NVIDIA Triton 3.8+ & CUDA C++ / C99）**：`kernel_backend="auto"` により macOS（M1〜M5 MPS/Metal）と Linux/Colab（T4/L4/A100/H100 CUDA/Triton）で透過的に動作し、631 件の単体テストで数値整合性とメモリ不変条件を検証済み。

<p align="center">
  <img src="./results/figures_1b/01_1b_loss_vs_tokens.svg" width="49%" alt="1B FineWeb-Edu Validation Loss vs Tokens" />
  <img src="./results/figures_1b/03_1b_memory_breakdown.svg" width="49%" alt="1B Memory Breakdown Across Methods" />
</p>

---

## 概要（Abstract）

エッジ端末や単一 GPU ワークステーションにおけるニューラルネットワークおよび大規模言語モデル（LLM）の学習では、推論時のモデル重みそのものよりも、誤差逆伝播法（BP）が要求する FP32 マスタ重み、$(O, I)$ 重み勾配テンソル、1 次・2 次オプティマイザモーメント（$8P$〜$12P$ Bytes）、および全精度の中間層活性化キャッシュがメモリボトルネックとなる。一方、潜在重みを持たない純粋な離散ビット反転則は多層アーキテクチャにおいて学習が破綻する。

本研究ではまず、ビット独立ブール最適化における**表現トリレンマ**（ビット数 $B \ge 2$ のいかなるスカラー符号も、①ビット独立単調性・②ハミング距離 1 の崖なし遷移・③$2^B$ の指数表現容量を同時達成できないこと）を定式化する。この離散符号限界と連続最適化のメモリ壁を同時に克服するため、IEEE-754 / FP8（`float8_e4m3fn`, `float16`, `bfloat16`, `float32`）と単調順序付き符号付き整数（`int8`/`int16`/`int32`）の間の分岐なし自己逆ビット全単射 $\Phi$ を利用した **Ordered-ULP Stochastic Rounding（SR-ULP）** を提案する。SR-ULP は FP32 マスタ重みを持たずに隣接浮動小数点 ULP（$o_0$ と $o_0 \pm 1$）間の厳密な不偏確率的丸め（$\mathbb{E}[\mathrm{decode}(o_{\mathrm{new}})] = W_{\mathrm{tgt}}$）を In-Place で実行する。

さらに SR-ULP を、**Apple Silicon Metal**・**NVIDIA OpenAI Triton 3.8+ / CUDA C++（SM89+ FP8 Tensor Core 対応）**・**C99** 上に実装したモジュラーな**信用割り当て**および**部分空間適応**機構と統合した：
1. **ゼロ状態・局所／層並列信用割り当て**：PCG32 ハッシュから GPU レジスタ内で Rademacher フィードバック行列を合成する Stateless Sign-DFA（記憶容量 `0 B`）、1-bit ReLU/LeakyReLU・2-bit GELU/SiLU 導関数ゲート、非線形サロゲートフィードバック（NDFA / TD-NDFA）、および $K$-hop 層並列 Skip-SDFA。
2. **4-Pillar Transformer 学習と低ランク部分空間モーメント融合（`SR-ULP + APOLLO` / `Sketch-APOLLO`）**：永続状態 0 B の融合 Causal SDPA VJP、2 の冪（`row_e8m0` / `token_e8m0`）FP8 スケーリング、幅整合信頼領域アニーリング、および記憶 0 B の決定論的 Box-Muller 射影によるランク $r$ モーメント（`BF16-SR` または `FP32`）を 1 Byte/param の `FP8Linear` / `FP8Embedding` 重みと融合。

全 631 件の単体テストと、MNIST/Fashion-MNIST/CIFAR-10/100・ResMLP・ViT・MLP-Mixer・EleutherAI Pythia（14M〜410M）・**FineWeb-Edu 上の 1.01B パラメータ LLM 事前学習**（Apple M5 16GB MPS と NVIDIA L4 24GB CUDA の双方で検証）を通じ、Zero-State `SR-ULP (FP8)` は永続学習状態を **1.0005 B/param（1B で `965 MB`、`BP + AdamW FP16` 比 1/8.0）** に圧縮しつつ L4 上で `BP + AdamW FP16` を上回るスループット（**3,155〜4,399 tok/s**）を達成した。さらに `4-Pillar SR-ULP + APOLLO (FP8)` は **1.87〜2.73 B/param** で 1B FineWeb-Edu Test PPL **977.4** に到達し、`BP + AdamW FP16`（**1,422.4 PPL**, `7.73 GB`）および `BP + APOLLO FP16`（**994.9 PPL**, `5.55 GB`）の双方を凌駕した。

---

## クイックスタート（3 行での FP8 In-Place 学習導入）

任意の標準 PyTorch モデルを `convert_to_fp8(model)` で真の 1 Byte/param 層（`FP8Linear` / `FP8Embedding`）へ In-Place 変換し、`loss.backward()` なしで `SRULPOptimizer` による学習を実行できます（完全な動作例は [examples/quickstart_fp8.py](./examples/quickstart_fp8.py)）。

```python
import torch, torch.nn as nn
from gray_ap import SRULPOptimizer, convert_to_fp8, convert_from_fp8

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
model = nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.LeakyReLU(0.05), nn.Linear(512, 10)).to(device)

# 1. 全 nn.Linear を 1 Byte/param の FP8Linear へ変換（Metal / Triton / FP8 Tensor Core 自動選択）
convert_to_fp8(model, use_fused_forward=True, kernel_backend="auto")

# 2. 追加オプティマイザ状態 0 B・勾配テンソル 0 B・フィードバック行列 0 B のオプティマイザを接続
opt = SRULPOptimizer(model, float_dtype="fp8", lr=0.10, kernel_backend="auto")

# 3. 順伝播 + In-Place SR-ULP 更新（autograd グラフ構築・loss.backward() 不要）
logits = model(torch.randn(128, 1, 28, 28, device=device, dtype=torch.float16))
opt.step(logits=logits, target=torch.randint(0, 10, (128,), device=device))

# 推論デプロイ用に標準 nn.Linear (FP16) へ書き戻す場合（任意）
exported_model = convert_from_fp8(model, dtype=torch.float16, inplace=False)
```

- **ローカル環境セットアップ（macOS Apple Silicon / Linux CUDA）**：
  ```bash
  uv sync
  uv run pytest -q
  uv run python examples/quickstart_fp8.py
  ```
- **Google Colab（T4 / L4 / A100 / H100 CUDA）**：[colab/SR_ULP_Colab_CUDA.ipynb](./colab/SR_ULP_Colab_CUDA.ipynb) を開くか、`bash colab/setup_colab.sh` を実行（詳細は [colab/README.md](./colab/README.md)）。

---

## 1. 背景：学習時メモリの壁（The Training Memory Wall）

パラメータ数 $P$ のモデルを標準的な誤差逆伝播法（`BP + AdamW` や Straight-Through Estimator `FP8-STE`）で学習する際、推論重み本体が $1P$〜$2P$ Bytes であっても、学習時には以下の補助メモリが支配的となる：

1. **FP32 マスタ重みとオプティマイザ状態**：FP32 マスタ重み（$4P$ B）＋ AdamW の 1 次・2 次モーメント $m, v$（FP32 で $8P$ B、FP16 でも $4P$ B）。
2. **重み勾配テンソル**：各層の $\nabla_W \mathcal{L} \in \mathbb{R}^{O \times I}$（FP32 で $4P$ B、FP16 で $2P$ B）。
3. **順伝播活性化キャッシュ**：逆伝播の直列ロック（Backward Locking）が解けるまで全 $L$ 層で保持される中間テンソル。

結果として、`FP8-STE + AdamW` は **$17P$ Bytes**、`BP + AdamW (FP32)` は **$16P$ Bytes**、`BP + AdamW (FP16)` でも **$8P$ Bytes** の永続メモリを消費し、1B パラメータ規模では重み本体が約 1 GB（FP8）であるにもかかわらず学習に 8〜16 GB 以上の VRAM を要する。

一方、マスタ重みを廃して離散ビット反転（AP 法 [4] 等）やナイーブな低精度 In-Place 更新を行うと、①多ビット符号の極性反転・桁上がり崖、②微小勾配の丸め消失（Quantization Swamping）、③深い層や Transformer における信用割り当てとチャネル間曲率の不均一性により、学習が停滞・発散する。本研究はこれらを**符号理論・確率的丸め・信用割り当て・低ランク適応・GPU カーネル融合**の 5 階層から体系的に解決する。

---

## 2. SR-ULP の理論（Theoretical Foundations）

### 2.1 純粋ビット独立更新における「表現トリレンマ」

まず、連続マスタ重みを一切持たず、スカラー重みを $B$ ビットのブール状態 $\mathbf{g} = (g_0, \dots, g_{B-1}) \in \{0, 1\}^B$ のみで表し、各ビット $g_k$ が**他ビット $\mathbf{g}_{-k}$ を参照せず独立に**局所誤差から反転する学習則を考える。整数復号写像 $D: \{0, 1\}^B \to \mathbb{Z}$ に対し、単一ビット反転の変化量を $\Delta_k(\mathbf{g}_{-k}) = D(g_k=1, \mathbf{g}_{-k}) - D(g_k=0, \mathbf{g}_{-k})$ とおく。

- **条件 1（ビット独立単調性）**：任意の $k$ について、他ビット $\mathbf{g}_{-k}$ によらず反転極性が一定（$\forall \mathbf{g}_{-k},\; \Delta_k(\mathbf{g}_{-k}) > 0$）。
- **条件 2（ハミング崖の不在 / 単位ステップ平滑性）**：任意の単一ビット反転が最小量子化刻みを与える（$\forall k, \mathbf{g}_{-k},\; |\Delta_k(\mathbf{g}_{-k})| = 1$）。
- **条件 3（指数表現容量）**：$B$ ビットで $|D(\{0, 1\}^B)| = 2^B$ 通りの異なる値を表現する。

> **命題 1（表現トリレンマ）**：任意の復号写像 $D: \{0, 1\}^B \to \mathbb{Z}$ において、$B \ge 2$ のとき条件 1・2・3 を同時に満たす符号は存在しない。
>
> **証明**：条件 1 と 2 が同時に成立するとき、すべての $k \in \{0, \dots, B-1\}$ および任意の $\mathbf{g}_{-k}$ に対して $\Delta_k(\mathbf{g}_{-k}) = +1$ となる。したがって $D(\mathbf{g})$ はハミング重みの一次式
>
> $$
> D(\mathbf{g}) = D(\mathbf{0}) + \sum_{k=0}^{B-1} g_k
> $$
>
> に一意に定まる。このとき値域の濃度は $B + 1$ 通りであり、$B \ge 2$ において $B + 1 < 2^B$ となって条件 3 に矛盾する。$\square$

特に、隣接整数間のハミング距離が 1 である**反射グレイコード（Reflected Gray Code）**は条件 2・3 を満たすが、ビット $k$ の反転極性が上位ビットの累積 XOR パリティ $P_k = \bigoplus_{j < k} g_j$ に応じて $\mathrm{sign}(\Delta_k) = (-1)^{P_k}$ と反転するため条件 1 に違反し、パリティ非参照では半数の状態で更新が逆走する（MNIST で `35.54%` まで崩壊、第 4.4 節参照）。したがって、$2^8$〜$2^{16}$ の指数的表現容量と単調な微小更新を両立するには、ビット独立反転ではなく**ワード全体の順序構造を保った 1-ULP 確率遷移**が本質的に必要となる。

---

### 2.2 IEEE-754 / FP8 の順序整数全単射（Ordered-Integer Bijection $\Phi$）

IEEE-754 浮動小数点（`float16`, `bfloat16`, `float32`）および `float8_e4m3fn`（ビット幅 $W \in \{8, 16, 32\}$）は、「符号 1 bit ＋ バイアス付き指数 ＋ 仮数」の符号絶対値構造を持つ。浮動小数点値 $w$ の生ビット列を符号付き 2 の補数整数として再解釈した値を $s = \mathrm{bitcast}_{\mathbb{Z}_W}(w) \in [-2^{W-1}, 2^{W-1}-1]$、絶対値マスクを $M = 2^{W-1} - 1$（8-bit で `0x7F`、16-bit で `0x7FFF`、32-bit で `0x7FFFFFFF`）とおき、写像 $\Phi: \mathbb{Z}_W \to \mathbb{Z}_W$ を次式で定義する（[src/gray_ap/float_ap.py](./src/gray_ap/float_ap.py)）：

$$
\Phi(s) = \begin{cases}
s \oplus M & (s < 0) \\
s & (s \ge 0)
\end{cases}
\;= s \oplus \bigl((s \gg (W - 1)) \mathbin{\&} M\bigr)
$$

この写像 $\Phi$ は以下の数学的性質を持つ：
1. **分岐なし自己逆全単射（Involution）**：右算術シフトとビット論理演算 2 回のみで評価でき、逆写像は自分自身に一致する（$\Phi^{-1}(o) = \Phi(o)$）。
2. **厳密な順序同型性（Strict Order Isomorphism）**：任意の有限浮動小数点数 $w_1, w_2 \in [-w_{\max}, +w_{\max}]$ に対し（$-0.0$ を $+0.0$ に正規化した上で）
   $$
   w_1 < w_2 \iff \Phi(\mathrm{bitcast}(w_1)) < \Phi(\mathrm{bitcast}(w_2))
   $$
   が厳密に成り立つ。
3. **指数境界を跨ぐ厳密な 1-ULP 隣接性**：順序整数空間における $o \mapsto o \pm 1$ の整数加減算は、仮数部から指数部（binade 境界）への桁上がり・桁借りを含めて、浮動小数点空間の隣接表現可能値 $\mathrm{nextafter}(w, \pm\infty)$ への遷移と 1 対 1 に一致する。
4. **ハードウェアレベルでの `NaN` / `Inf` 排除**：有限上限 $\pm w_{\max}$ に対応する順序整数閉区間 $[o_{\min}, o_{\max}]$ で整数クランプを行うだけで、特殊値領域（`NaN`, `±Inf`）への遷移が構造的に不可能となる。

---

### 2.3 順序整数空間における不偏確率的 ULP 丸め（SR-ULP）と収束特性

重みテンソル $W_l$（FP16、または行スケール / テンソルスケール $\alpha_l$ 付き `float8_e4m3fn`）に対し、局所降下方向 $\Delta W_l$（基本形では $-\eta G_l - \eta \lambda W_l$）から定まる連続目標値を

$$
W_{\mathrm{tgt}} = \mathrm{clamp}\bigl(W_l + \Delta W_l,\; -w_{\max, l},\; +w_{\max, l}\bigr)
$$

とする（スケール付き FP8 の場合はコード空間 $Q_{\mathrm{tgt}} = W_{\mathrm{tgt}} / \alpha_l$ で同様に評価する）。$W_{\mathrm{tgt}}$ を挟む隣接浮動小数点格子対 $(v_0, v_1)$ は、順序整数空間において $o_0 = \Phi(\mathrm{bitcast}(\mathrm{cast}(W_{\mathrm{tgt}})))$、$v_0 = \mathrm{decode}(o_0)$、方向 $\mathrm{dir} = \mathrm{sign}(W_{\mathrm{tgt}} - v_0) \in \{-1, 0, +1\}$ として

$$
o_1 = \mathrm{clamp}(o_0 + \mathrm{dir},\; o_{\min},\; o_{\max}), \qquad v_1 = \mathrm{decode}(o_1)
$$

で即座に求まる（`float8_e4m3fn` カーネルでは 256 要素共有メモリ LUT 上の 8 ステップ二分探索により $v_0 \le Q_{\mathrm{tgt}} \le v_1$ を満たす隣接順序整数対 $(o_0, o_0+1)$ を決定）。一様乱数 $u \sim \mathcal{U}[0, 1)$ を座標シード付き PCG32 ハッシュからレジスタ内で生成し、遷移確率

$$
p = \mathrm{clamp}\left(\frac{|W_{\mathrm{tgt}} - v_0|}{|v_1 - v_0|},\; 0,\; 1\right), \qquad
o_{\mathrm{new}} = \begin{cases}
o_1 & (u < p) \\
o_0 & (u \ge p)
\end{cases}
$$

によって $\mathrm{bitcast}^{-1}(\Phi^{-1}(o_{\mathrm{new}}))$ を元の低精度重みメモリへ In-Place で書き戻す。

> **命題 2（SR-ULP の厳密不偏性と有界丸め分散）**：任意の隣接格子対 $(v_0, v_1)$（局所 ULP 幅 $\Delta_{\mathrm{ULP}} = |v_1 - v_0|$）上の目標値 $W_{\mathrm{tgt}} \in [\min(v_0, v_1), \max(v_0, v_1)]$ に対し、更新後重み $\tilde{W} = \mathrm{decode}(o_{\mathrm{new}})$ は次を満たす：
>
> $$
> \mathbb{E}[\tilde{W} \mid W_{\mathrm{tgt}}] = (1 - p)v_0 + p v_1 = W_{\mathrm{tgt}}, \qquad
> \mathrm{Var}[\tilde{W} \mid W_{\mathrm{tgt}}] = p(1 - p)\Delta_{\mathrm{ULP}}^2 \le \frac{1}{4}\Delta_{\mathrm{ULP}}^2
> $$

**安定化・高精度化のための数理機構**：
- **微小勾配の確率的積分（Swamping の解消）**：$|\Delta W_l| \ll \Delta_{\mathrm{ULP}}$ であっても確率 $p = |\Delta W_l| / \Delta_{\mathrm{ULP}} > 0$ で 1-ULP 遷移が生じるため、Round-to-Nearest（RTN）では完全にゼロ化される微小更新が複数ステップの期待値として損失なく蓄積される。
- **幅スケーリング整合 $w_{\mathrm{rms}}$ と逆温度アニーリング（Trust-Region Cooling）**：隠れ層次元 $d_{\mathrm{in}}$ が大きくなるほど初期重みの標準偏差は $\sigma_W \propto 1/\sqrt{d_{\mathrm{in}}}$ で縮小する（例：`Pythia-1B` の $d=2048$ では $\sigma_W \approx 0.022$）。固定スケールでは FP8 の上位 binade が遊休化するため、層ごとの初期 RMS に合わせた動的格子スケーリング（`row_e8m0`：2 の冪指数 8-bit スケールで丸め誤差ゼロ）および行単位の最大更新幅制限 `step_cap`、さらに学習終盤に向けて実効信頼領域を冷却する $w_{\max}$ / $\tau$（Softmax 誤差温度）アニーリングを導入している。
- **1-ULP LayerNorm バイアス補償**：事前学習済みモデルを FP8 へ量子化した際の重み丸め残差 $\Delta W = W_{\mathrm{orig}} - W_{\mathrm{fp8}}$ が生む平均出力ドリフトを、直前 LayerNorm / バイアスの 1-ULP 調整で吸収し、追加メモリ 0 B でゼロショット PPL 劣化を大幅に抑える（`Pythia-70M` で `265.1 → 142.2`）。

---

### 2.4 信用割り当て階層（Credit Assignment Hierarchy）

SR-ULP は「重みの低精度 In-Place 更新器」として、タスクのメモリ予算や並列性要件に応じて以下の信用割り当て方式をシームレスに切り替えられる（[src/gray_ap/float_ap.py](./src/gray_ap/float_ap.py), [src/gray_ap/ndfa.py](./src/gray_ap/ndfa.py)）：

1. **Stateless Sign-DFA（SDFA）＋ 1-bit / 2-bit 活性化導関数ゲート（追加メモリ 0 B）**：
   - 出力誤差 $E_L$ を固定 Rademacher 行列 $B_l \in \{-1/\sqrt{H_l}, +1/\sqrt{H_l}\}^{C \times H_l}$ で各隠れ層へ直接射影する際、$B_l$ を VRAM に一切保持せず層シード $s_l$ と座標 $(c, h)$ の **PCG32 ハッシュ最上位ビットから GPU レジスタ内でオンザフライ合成**する（フィードバック記憶 **0 Bytes**）。大語彙 LLM（$V = 50,304$）では低次元部分空間を経由する **Subspace SDFA** により射影計算量を $\mathcal{O}(V \to r_{\mathrm{sub}})$ に圧縮する。
   - 順伝播時の活性化前出力 $Z_l$ は破棄し、ReLU / LeakyReLU では **1-bit 符号マスク** $\mathbf{1}[Z_l > 0]$（FP16 比 **1/16**）、Transformer の GELU / SiLU では区分導関数を近似する **2-bit パックゲート**（FP16 比 **1/8**）のみを保持する。
2. **NDFA / TD-NDFA（非線形サロゲートフィードバック）と $K$-hop Skip-SDFA（層並列実行）**：
   - 固定線形射影では捉えにくい残差ブロック・注意機構の非線形ヤコビアンを軽量サロゲート網または時間差分（TD-NDFA）で近似。
   - **$K$-hop Skip-SDFA（`skip_recompute=True` 対応）**：$K$ ブロック単位の局所スキップ射影とブロック内再計算を組み合わせることで、1B モデルの物理活性化キャッシュを **258.1 MB → 50.0 MB（約 1/5.2）** まで削減しつつ、複数層の更新カーネルを並列ディスパッチ（Layer-Parallel）できる。
3. **4-Pillar End-to-End Transformer 信用割り当て（高精度 LLM 学習）**：
   深い自己注意 Transformer において BP との勾配方向余弦を **$\cos_{\mathrm{credit}} = 0.9895\text{〜}0.9898$**（1.01B モデル実測）まで引き上げる 4 本柱：
   - **Pillar 1（残差ストリーム厳密伝搬と動的量子化）**：残差経路の誤差伝搬を保ちつつ、中間活性化を `fp8` または `token_e8m0` で省メモリ保持。
   - **Pillar 2（永続状態 0 B の融合 Causal SDPA VJP）**：$O(T^2)$ の Attention 行列をキャッシュせず、2 の冪コタンジェント事前スケーリング付き Flash/SDPA ブロック単位 VJP（`_sdpa_causal_vjp`）によりアンダーフローなしで厳密な $(dQ, dK, dV)$ を局所再構成。
   - **Pillar 3（Newton-Schulz 直交化と部分空間コンディショニング）**：ランダム・低ランク射影の特異値崩壊を防ぎ、深いブロックへの信号減衰を抑制。
   - **Pillar 4（チャネル適応スケーリング / 低ランク部分空間モーメント融合）**：次節で述べる APOLLO / Sketch-APOLLO モーメントとの融合。

---

### 2.5 低ランク適応モーメントとの融合（`SR-ULP + APOLLO` / `Sketch-APOLLO`）

本研究の要因分解実験（第 4.3 節の $5 \times 4$ 行列および第 4.1 節の 1B 実験）が明らかにした重要な理論的知見は、**大規模 Transformer における `Zero-State SR-ULP` と `BP + AdamW` の収束差の本質は「FP8 量子化誤差」ではなく「Attention QKV・MLP・Embedding 間の極端なチャネル曲率不均一性（SGD vs 適応二次スケーリングの差）」にある**という点である。

そこで我々は、Zhu ら [11] の **APOLLO（Approximated Gradient Scaling for Memory Efficient LLM Optimization）** の正準アルゴリズムを [src/gray_ap/apollo_core.py](./src/gray_ap/apollo_core.py) に統合し、**1-byte FP8 重み上の In-Place SR-ULP 更新**と融合した：

1. **記憶容量 0 B の決定論的 Box-Muller ガウス射影**：200 ステップごとに更新されるシード $s_e$ から、乱数射影行列 $P_t \in \mathbb{R}^{I \times r}$（$O \ge I$ の場合、$\mathcal{N}(0, 1/r)$）を GPU カーネル内でオンザフライ生成し（射影行列の永続メモリ **0 B**）、局所勾配 $G_l \in \mathbb{R}^{O \times I}$ を低ランク空間 $R_t = G_l P_t \in \mathbb{R}^{O \times r}$（$r \ll \min(O, I)$）へ射影する。
2. **低ランク Adam モーメント（`FP32` または不偏確率的丸め `BF16-SR`）**：$(O, r)$ サイズの極小バッファ $(M_t, V_t)$ 上でのみ EMA 更新を行い、チャネルごとの適応スケーリング係数
   $$
   s_{t, i} = \frac{\bigl\| \hat{M}_{t, i, :} / (\sqrt{\hat{V}_{t, i, :}} + \epsilon) \bigr\|_2}{\| R_{t, i, :} \|_2 + 10^{-8}}
   $$
   と Fira ノルム成長リミッタ（$\|\tilde{G}_t\|_F / \|\tilde{G}_{t-1}\|_F \le \gamma = 1.01$）を CPU-GPU 同期なしで適用する。さらに `BF16-SR` モード（`round_f32_to_bf16_sr`）では低ランクモーメント自体も不偏確率的丸めにより `bfloat16` で保持し、モーメントメモリをさらに半減させる。
3. **In-Place FP8 SR-ULP 書き戻し**：スケーリング済み更新量 $\Delta W_l = -\eta_t \cdot \mathrm{diag}(\mathbf{s}_t) G_l - \eta \lambda W_l$ をそのまま 1-byte `FP8Linear` 重み上の不偏 SR-ULP 丸めへ渡し、FP32 マスタ重みを一切持たずに更新を完結させる。
4. **超省メモリ変種 `Sketch-APOLLO`（`1.026 B/param`）**：語彙 Embedding や LM Head を含む全 2D 行列にランク $r=32$ の信頼領域クランプ付きスケッチモーメントを適用することで、**1.01B モデル全体の追加オプティマイザ状態をわずか 24.2 MB（重み込み定常 995.0 MB）** に抑える。

---

## 3. マルチバックエンド融合カーネルとシステム設計

[src/gray_ap/kernels/dispatcher.py](./src/gray_ap/kernels/dispatcher.py) は実行デバイスとデータ型を自動判定し、以下のバックエンドを対称的にディスパッチする：

| バックエンド | 実装モジュール | 主なハードウェア・融合カーネル機能 |
|---|---|---|
| **Apple Silicon Metal** (`metal`) | [src/gray_ap/kernels/metal.py](./src/gray_ap/kernels/metal.py) | 64×64 タイル外積 $\frac{1}{B}E_l^\top X_l$ ＋ PCG32 ＋ 順序整数 FP16/FP8 SR-ULP In-Place 更新（**勾配バッファ 0 B**）、256 要素共有メモリ LUT 直接 FP8 GEMM、Stateless Sign-DFA ＋ 1b/2b ゲート融合、`libIOReport` 実測電力（J/W）プロファイラ |
| **NVIDIA Triton 3.8+ / CUDA C++** (`triton`, `cuda`) | [src/gray_ap/kernels/cuda_triton.py](./src/gray_ap/kernels/cuda_triton.py) | 符号なし `uint32` PCG32 Triton JIT 融合 SR-ULP カーネル、CUDA C++ 64×64 インライン拡張、**SM89+（L4 / H100）ハードウェア FP8 Tensor Core（`torch._scaled_mm`）**、融合 APOLLO 低ランク射影・Softmax-CE 残差カーネル |
| **Edge C99** (`cpu_c`) | [src/gray_ap/kernels/cpu_c/](./src/gray_ap/kernels/cpu_c) | 外部依存ゼロの単一ヘッダ C99 実装（マイコン・組込み CPU 向け順序整数 SR-ULP & ビットパック演算） |

### 1.01B モデル（`Pythia-1B`, $P = 1,011,781,632$, $B=4, T=256$）における厳密メモリ内訳

| 手法 | 重み (MB) | Opt 状態 (MB) | 勾配 $\nabla W$ (MB) | 永続 Bytes/Param | 実測定常 RAM (MB) | 特徴 |
|---|---:|---:|---:|---:|---:|---|
| `BP + AdamW (FP32)` | 3,859.6 | 7,719.3 | 3,859.6 | **16.00 B** | **OOM (>15.4 GB)** | 16 GB ユニファイドメモリ超過 |
| `BP + AdamW (FP16 + FP32 mom)` | 1,929.8 | 7,719.3 | 0.0 (step後解放) | **10.00 B** | 9,684.1 MB | スワップ発生で極端な速度低下 |
| `BP + AdamW (FP16)` | 1,929.8 | 3,859.6 | 1,929.8 | **8.00 B** | 7,747.3 MB | 標準半精度ベースライン |
| `BP + APOLLO (FP16)` [11] | 1,929.8 | 1,671.3 | 1,929.8 | **5.73 B** | 5,589.0 MB | BP 勾配テンソル $2P$ が残存 |
| `ECO (FP8, Masterless)` | 965.0 | 3,860.2 | 0.0 | **5.00 B** | 4,843.1 MB | フルサイズモーメントを保持 |
| **`SR-ULP 4-Pillar + APOLLO (FP8)`** | **965.0** | **1,671.3** | **0.0** | **2.73 B** | **2,668.2 MB** | **最高精度（`BP+APOLLO` 超え）** |
| **`SR-ULP 4-Pillar + APOLLO (FP8, BF16-SR)`** | **965.0** | **835.6** | **0.0** | **1.87 B** | **1,818.6 MB** | **BF16-SR モーメントで `1/4.26` RAM** |
| **`SR-ULP 4-Pillar + Sketch-APOLLO (FP8)`** | **965.0** | **24.2** | **0.0** | **1.03 B** | **995.0 MB** | **全 2D ランク 32、`BP+AdamW` 超え** |
| **`SR-ULP 4-Pillar Zero-State (FP8)`** | **965.0** | **0.0** | **0.0** | **1.0005 B** | **968.9 MB** | **追加状態 0 B・`1/8.0` RAM・最速級** |
| **`SR-ULP Streaming Block-Local (FP8)`** | **965.0** | **0.0** | **0.0** | **1.0005 B** | **968.9 MB** | **物理活性化わずか 17.0 MB（ピーク 1.12 GB）** |

---

## 4. ベンチマーク結果（Comprehensive Empirical Results）

### 4.1 1.01B パラメータ LLM 事前学習（FineWeb-Edu, `Pythia-1B`）

`Pythia-1B` アーキテクチャ（$L=16, d=2048, d_{\mathrm{ff}}=8192, V=50,304$, 総パラメータ数 **$1,011,781,632$**）を用い、FineWeb-Edu トークン列（$B=4, T=256$, 300 steps = $307,200$ tokens, WSD 学習率スケジュール）上で **NVIDIA L4（24 GB VRAM, Ada SM89 FP8 Tensor Core + Triton）** と **Apple M5（16 GB Unified RAM, Metal Compute Shaders + 実測電力計）** の双方で評価した（[results/colab_cuda/long_300step_comparison.json](./results/colab_cuda/long_300step_comparison.json), [results/fineweb_edu_1b_results.json](./results/fineweb_edu_1b_results.json)）。

#### (A) NVIDIA L4 CUDA（24 GB, SM89 FP8 Tensor Core）300-Step 比較

| 手法 | 重み精度 | 定常 VRAM (MB) | ピーク VRAM (MB) | スループット (tok/s) | Final Val Loss | Final Test Loss | **Final Test PPL** ↓ |
|---|:---:|---:|---:|---:|---:|---:|---:|
| `BP + AdamW (FP16)` | FP16 | 7,727.4 | 9,665.4 | 3,123.5 | 7.3278 | 7.2601 | 1,422.42 |
| `BP + APOLLO (FP16, matched LR)` | FP16 | 5,551.0 | 6,271.5 | 1,682.7 | 6.9960 | 6.9027 | 994.93 |
| **`SR-ULP 4-Pillar Zero-State (FP16)`** | FP16 | **1,929.8 (1/4.0)** | **3,506.4** | **3,274.6 (1.05×)** | 7.5039 | 7.4371 | 1,697.81 |
| **`SR-ULP 4-Pillar Zero-State (FP8)`** | **FP8 (1B)** | **965.4 (1/8.0)** | **2,602.9** | **3,154.6 (1.01×)** | 7.5062 | 7.4425 | 1,706.96 |
| **`SR-ULP 4-Pillar + APOLLO (FP16)`** | FP16 | **3,605.1 (1/2.1)** | 5,197.1 | **1,786.3** | **6.9715** | **6.8803** | **972.93** |
| **`SR-ULP 4-Pillar + APOLLO (FP8)`** | **FP8 (1B)** | **2,640.7 (1/2.9)** | **4,278.7** | **1,750.4** | **6.9784** | **6.8849** | **977.43** |

> **注目点（NVIDIA L4）**：
> - `SR-ULP 4-Pillar + APOLLO (FP8)` は 1 Byte/param の FP8 重み上で直接 In-Place 更新を行いながら、**FP16 版との差わずか 0.0046 nats（Test PPL `977.43` vs `972.93`）** で収束し、`BP + AdamW (FP16)`（`1,422.42`）だけでなく正準 `BP + APOLLO (FP16)`（`994.93`）も上回りつつ、定常メモリを **7,727 MB → 2,641 MB（1/2.93）**、ピーク VRAM を **9,665 MB → 4,279 MB（1/2.26）** に削減した。
> - 純粋ゼロ状態の `SR-ULP 4-Pillar Zero-State (FP8)` は定常 **965.4 MB（1/8.0）** で動作し、SM89 FP8 Tensor Core と Triton 融合カーネルにより `BP + AdamW (FP16)` より高速（短ステップ定常計測では **4,398.9 tok/s** vs `BP + AdamW` **3,024.8 tok/s** = **1.45 倍高速**）に動作する。

#### (B) Apple M5 MPS（16 GB ユニファイドメモリ）300-Step 比較（実測消費エネルギー付き）

| 手法 | 定常 RAM (MB) | スループット (tok/s) | 平均電力 / 総エネルギー | Final Test Loss | **Final Test PPL** ↓ |
|---|---:|---:|---:|---:|---:|
| `BP + AdamW (FP32)` | **OOM (>15.4 GB)** | — | — | — | OOM |
| `BP + AdamW (FP16)` | 7,747.3 | 743.6 | 6.38 W / 2,642 J | 7.2612 | 1,423.92 |
| `ECO (FP8)` | 4,843.1 | 233.1 | 5.31 W / 6,975 J | 7.2724 | 1,440.02 |
| `BP + APOLLO (FP16)` | 5,556.9 | 333.8 | 5.21 W / 3,728 J | 6.9642 | 1,058.02 |
| **`SR-ULP 4-Pillar Zero-State (FP16)`** | **1,936.8 (1/4.0)** | **934.9 (1.26×)** | **7.53 W / 2,473 J** | 7.3937 | 1,625.76 |
| **`SR-ULP 4-Pillar Zero-State (FP8)`** | **968.9 (1/8.0)** | 544.8 | 7.31 W / 4,097 J | 7.4294 | 1,684.80 |
| **`SR-ULP Skip-SDFA K=2 + Sketch-APOLLO (FP8)`** | **995.0 (1/7.8)** | **712.1** | 6.99 W / 3,013 J | **7.1414** | **1,263.24** |
| **`SR-ULP 4-Pillar + Sketch-APOLLO (FP8)`** | **995.0 (1/7.8)** | 459.0 | 7.55 W / 5,056 J | **7.1475** | **1,270.86** |
| **`SR-ULP 4-Pillar + APOLLO (FP8, BF16-SR mom)`** | **1,818.6 (1/4.3)** | 598.3 | 6.20 W / 3,186 J | **6.8893** | **981.68** |
| **`SR-ULP 4-Pillar + APOLLO (FP8)`** | **2,668.2 (1/2.9)** | 627.7 | 6.87 W / 3,361 J | **6.8904** | **982.76** |
| **`SR-ULP 4-Pillar + APOLLO (FP16)`** | 3,636.1 (1/2.1) | 679.1 | 6.28 W / 2,843 J | **6.8872** | **979.64** |

#### (C) 1.01B 同一状態更新整列度（6-Metric Update Alignment Probe）とモデルスケーリング則（70M→1B）

<p align="center">
  <img src="./results/figures_1b/06_1b_layerwise_alignment.svg" width="49%" alt="1B Layerwise Gradient Alignment" />
  <img src="./results/figures_1b/05_model_size_scaling_law.svg" width="49%" alt="Model Size Scaling Law 70M to 1B" />
</p>

同一重み・同一バッチから計算した真の BP 勾配および正準オプティマイザ更新に対する整列度（1.01B 全 65 層）：
- **信用割り当て精度**：`4-Pillar` は FP16 で **$\cos_{\mathrm{credit}} = 0.9898$**、FP8 でも **$\cos_{\mathrm{credit}} = 0.9895$** を達成。
- **不偏確率的丸めの検証**：`SR-ULP + APOLLO (FP8)` において、丸め前更新と正準 APOLLO の余弦類似度は **$\cos_{\mathrm{update, pre}} = 0.9852$**、丸め後の解析的期待値との余弦は **$\cos(\mathbb{E}[\Delta W_{\mathrm{post}}], \Delta W_{\mathrm{pre}}) = 1.000000$** と機械精度で一致。1 ステップあたりの確率的 ULP 発火率は `20.4%`（単発 $\cos_{\mathrm{post}} = 0.332$）と疎でありながら、複数ステップにわたって不偏に積分されることで FP16 版と同一の Test PPL（`982.8` vs `979.6`）へ収束する。
- **スケーリング則 $L(N) = L_\infty + A N^{-\alpha}$**（`70M → 160M → 410M → 1.01B`）：漸近損失 $L_\infty$ は `BP + AdamW FP16` の **$2.823$** に対し、`SR-ULP + Sketch-APOLLO (FP8)` で **$2.833$**、`SR-ULP + APOLLO (FP8)` で **$2.482$** とパラメータ拡大に対して健全なべき乗スケーリングを示した。

---

### 4.2 EleutherAI Pythia（14M〜410M）スクラッチ学習・事前学習 Fine-Tuning・モデルサイズ上限

GPT-NeoX アーキテクチャ（語彙数 $50,304$、`FP8Embedding` + `FP8Linear`）における WikiText-2 評価結果（[results/pythia_llm_results.json](./results/pythia_llm_results.json), [results/rigorous_evaluation_results.json](./results/rigorous_evaluation_results.json)）：

1. **`Pythia-14M` スクラッチ学習**：`BP + AdamW (FP16)` の Test PPL **`856.44`**（`BP + AdamW FP32` は `1,035.68`）に対し、追加状態 0 B の `SR-ULP Step-Eff + Anneal (FP8)` は **`634.52`**、`SR-ULP Picard (FP8)` は **`647.15`**、完全 0 B フィードバックの `SR-ULP Orthogonal-SDFA (FP8)` でも **`606.84`** と、小規模データ領域での AdamW の過学習を抑えて低い Test PPL を達成。
2. **HuggingFace 事前学習済みモデルの Fine-Tuning（`EleutherAI/pythia-14m` & `pythia-70m`）**：
   - `Pythia-70M` において、`BP + AdamW (FP16)` の Test PPL **`94.94`** に対し、`SR-ULP E2E (FP16)` は **`68.51`**（`BP + AdamW FP32` の `65.15` に肉薄）、1 Byte/param の `SR-ULP 4-Pillar (FP8)` も **`95.36`**、`Streaming Block-Local (FP16)` は **`95.18`**、`Stateless SDFA (FP16)` は **`96.10`** を達成。
3. **固定 RAM 予算下での最大訓練可能モデルサイズ（14M → 31M → 70M → 160M → 410M）**：
   - `Pythia-410M`（$4.05 \times 10^8$ パラメータ）において、`SR-ULP Streaming (FP8)` は重み `386.7 MB` ＋ 活性化 `3.0 MB` ＝ **総学習メモリわずか `389.7 MB`（追加状態 `0 B`）** で動作し、`SR-ULP E2E (FP16)` は `BP + AdamW (FP16)` 比 **1.42 倍高速**（`1,639.6` vs `1,151.7 tok/s`、`BP + AdamW FP32` 比 **3.10 倍高速**）。
   - 独立サブプロセスでのハード RAM 制限（`1,536 MB` および `3,584 MB`）下では、`BP + AdamW`（FP32 / FP16 / Activation Checkpointing）がすべて **`Pythia-70M` まで**しか学習できないのに対し、`SR-ULP`（FP16 / Streaming FP8）は **`Pythia-410M`（5.8 倍のパラメータ規模）** を学習完走した。

---

### 4.3 多軸ベースライン比較・要因分解（5×4 / 3×3 Ablation）・深さスケーリング

[results/rigorous_evaluation_results.json](./results/rigorous_evaluation_results.json)、[results/paper_gaps_results.json](./results/paper_gaps_results.json)、[results/ablation_3x3_results.json](./results/ablation_3x3_results.json)、[results/layer_parallel_sdfa_results.json](./results/layer_parallel_sdfa_results.json) による厳密検証の主要知見：

<p align="center">
  <img src="./results/figures/08_pareto_quality_vs_memory.svg" width="49%" alt="Quality vs Memory Pareto Frontier" />
  <img src="./results/figures/12_memory_breakdown_stacked.svg" width="49%" alt="Stacked Memory Breakdown" />
</p>

1. **12〜33 手法横断比較と統計的有意性（5 シード、`Pythia-14M` FineWeb-Edu、Suites B & C）**：
   - `BP + AdamW`（ピーク `160.6 MB`）、`8-bit AdamW`（`133.8 MB`）、`GaLore`（`208.0 MB`）、`APOLLO`（`208.8 MB`）、`APOLLO-Mini`（`206.2 MB`）、`DFA`（`780.0 MB`）、`Forward Gradient (JVP)`（`109.1 MB`, Val PPL `54,161`）と比較し、`SR-ULP (FP8)` はピーク **`13.8 MB`（`BP+AdamW` 比 1/11.6）**、`SR-ULP + APOLLO (FP8)` はピーク **`41.1 MB`（`BP+APOLLO` 比 1/5.1）** で全 5 シード発散率 `0.0%` で目標損失 `9.0` に到達。
   - **512 MB 予算下の最大バッチサイズ（Suite C）**：`BP + APOLLO` が `B=24`、`BP + AdamW` が `B=32` で上限に達するのに対し、`SR-ULP (FP16 / FP8 / FP8+APOLLO)` はすべて上限最大の **`B=64`（2.0〜2.7 倍）** を収容。
2. **信用割り当て × 更新則の直交要因分解（3×3 ViT/ResMLP & 5×4 Transformer Matrix）**：
   - CIFAR-10 ViT（FP8）における 3×3 要因実験（`{BP, NDFA, DFA} × {SGD, SGD+SR-ULP, Newton-Schulz+SR-ULP}`）では、SR-ULP の確率的丸め単体で平均 **+2.39 pt**（DFA 上では `15.33% → 22.02%` = **+6.69 pt**）、Newton-Schulz 直交化で **+6.85 pt**、NDFA 非線形サロゲートで DFA 比 **+8.33 pt** 向上し、`NDFA + NS + SR-ULP (FP8)`（`35.83%`）は `BP + SGD (FP8)`（`35.20%`）を上回った。
   - Transformer 5×4 行列（`{BP, DFA, NDFA, SDFA, 4-Pillar} × {SGD, AdamW, APOLLO, SR-ULP}`）では、`4-Pillar + AdamW`（Val Loss `8.288`）が厳密 `BP + AdamW`（`8.410`）と同等以上に到達し、4-Pillar が Transformer の信用割り当てボトルネックをほぼ完全に解消していることを実証した。
3. **深さスケーリングと真の層並列（Layer-Parallel SDFA, $L \in \{4, 8, 12, 16\}$ & Suite D）**：
   - 逆伝播の直列依存を持たない `Layer-Parallel SDFA` は、深さ $L=16$ において逐次実行比 **1.56 倍**、`BP + AdamW (FP16)` 比で **2.23 倍高速**（`1.93 ms` vs `4.29 ms`）に動作し、`torch.profiler` 計測（$L=16, d=256$）における総オペレータ起動回数を `BP + AdamW` の **4,865 回 → 1,862 回（61.7% 削減）** に圧縮した。

---

### 4.4 画像分類・PEFT アダプタ・87.15M OOM 壁・表現トリレンマ検証（Route A & Beyond-MNIST）

#### (A) 3 データセット × 3 シード精度・メモリ・速度パレート比較（Route A: 3 層 MLP）

MNIST / Fashion-MNIST（`784→500→500→10`, $0.65\mathrm{M}$）および CIFAR-10（`3072→1024→512→10`, $3.68\mathrm{M}$）における 3 シード平均（[results/route_a_results.json](./results/route_a_results.json)）：

| 手法 | MNIST Best (%) | Fashion-MNIST Best (%) | CIFAR-10 Best (%) | CIFAR-10 Final (%) | CIFAR-10 学習 RAM | CIFAR-10 速度 (秒/ep) |
|---|---:|---:|---:|---:|---:|---:|
| `1 層線形 (BP + Adam FP16)` | 92.59 ± 0.01 | 84.42 ± 0.04 | 38.47 ± 0.53 | 36.54 ± 0.41 | 0.98 MB | 0.122s |
| `BP + Adam (FP32)` | 98.31 ± 0.01 | 89.45 ± 0.31 | **54.02 ± 0.23** | 52.77 ± 0.39 | 59.10 MB | 1.476s |
| `FP8-STE + Adam (FP32 master)` | 98.18 ± 0.10 | **89.51 ± 0.10** | 53.83 ± 0.22 | 52.37 ± 1.10 | 62.61 MB | 2.403s |
| `BP + Adam (FP16)` | **98.38 ± 0.10** | 89.31 ± 0.25 | 53.71 ± 0.73 | 52.44 ± 1.08 | 29.55 MB | 0.749s |
| `DFA + Adam (FP16)` [1] | 97.07 ± 0.11 | 86.53 ± 0.36 | 41.76 ± 0.74 | 39.14 ± 0.26 | 29.58 MB | 0.971s |
| `DRTP (FP16)` [2] / `MeZO (FP16)` [3] | 46.38 / 60.86 | 40.74 / 59.51 | 13.83 / 17.83 | 10.00 / 17.53 | 15.20 / 7.32 MB | 0.346s / 1.146s |
| **`SR-ULP: FP16 In-Place (Metal)`** | 96.65 ± 0.03 | 85.91 ± 0.21 | **53.69 ± 0.14** | **53.58 ± 0.07** | **8.16 MB (1/3.6)** | **0.371s (2.02×)** |
| **`SR-ULP: FP16 + FP8-Act (Metal)`** | 96.64 ± 0.02 | **86.05 ± 0.12** | 53.64 ± 0.06 | 53.52 ± 0.08 | **7.60 MB (1/3.9)** | **0.401s (1.87×)** |
| **`SR-ULP: FP8 + FP8-Act (Metal)`** | **96.55 ± 0.08** | 85.88 ± 0.22 | **53.33 ± 0.15** | **53.28 ± 0.21** | **4.09 MB (1/7.2)** | **0.614s (1.22×)** |

#### (B) 多クラス拡張（10 / 47 / 100 クラス）・凍結バックボーン PEFT・継続ドリフト適応（Beyond-MNIST）

[results/beyond_mnist_results.json](./results/beyond_mnist_results.json) より：
- **クラス数スケーリング（$C=10 \to 47 \to 100$, CIFAR-100 特徴分類）**：$C=100$ において `DFA + Adam (FP16)` が `23.29%`、`MeZO` が `0.91%` に低迷する中、`SR-ULP (FP16)` は **`41.90%`**、`SR-ULP (FP8)` は **`41.36%`** に到達し、`BP + AdamW (FP16)`（`40.27%`）および `BP + AdamW (FP32)`（`39.97%`）を上回った。
- **凍結バックボーン PEFT アダプタ学習（CIFAR-10）**：`SR-ULP (FP16)` **`64.40%`** / `SR-ULP (FP8)` **`64.30%`** を達成し、`BP + SGD (FP16)`（`64.29%`）と同等、`DFA + Adam`（`53.63%`）を **+10.7 pt** 凌駕。継続学習タスクでも `BP + AdamW (FP16)` 比 **1/6.5 の学習メモリ（0.71 MB vs 4.66 MB）** で分布ドリフトからの高速回復を実証。

#### (C) 87.15M パラメータ MLP におけるハード RAM 制限下の OOM 壁突破

独立サブプロセス上でメモリ上限を課した境界テスト（`L=6, H=4096, N=512`, $P=87.15\mathrm{M}$）：

| メモリ上限 (RAM Cap) | **Metal FP8 SR-ULP**<br>(実使用 79.2 MB) | **Metal FP16 SR-ULP**<br>(実使用 146.6 MB) | `BP + Adam FP16`<br>(実使用 577.8 MB) | `BP + Adam FP32`<br>(実使用 1,156.3 MB) | `FP8-STE + Adam`<br>(実使用 1,424.8 MB) |
|---:|:---:|:---:|:---:|:---:|:---:|
| **120 MB** | **OK (67.7 ms)** | OOM | OOM | OOM | OOM |
| **200 MB / 360 MB** | **OK (67.6 ms)** | **OK (37.6 ms)** | OOM | OOM | OOM |
| **650 MB** | **OK (68.0 ms)** | **OK (37.9 ms)** | OK (41.9 ms) | OOM | OOM |
| **1,200 MB** | **OK (67.2 ms)** | **OK (37.3 ms)** | OK (41.9 ms) | OK (111.2 ms) | OOM |

#### (D) 予備理論の実証：表現トリレンマの 4 緩和策 vs SR-ULP（MNIST 3 層 MLP）

| 符号・更新方式 | ビット独立 | 崖なし | 表現値数 | MNIST Best | MNIST Final | 挙動の要約 |
|---|:---:|:---:|---:|---:|---:|---|
| 対照: 純粋 Gray（パリティ非参照） | ○ | ○ | $2^B$ | 61.29% | 35.54% | 上位パリティ反転で半数が逆走し崩壊 |
| 緩和策 1: Popcount 単進 (`uint32`, 32b) | ○ | ○ | $B+1$ (33) | 86.45% | 86.45% | 安定収束するが解像度上限 $B+1$ で頭打ち |
| 緩和策 2: 通常 2 進 + 指数慣性 $2^{-j}$ (8b) | ○ | × | $2^B$ (256) | 75.98% | 62.18% | 桁上がり崖と高ビット MSB 凍結 |
| 緩和策 3: Gray + 1-bit XOR 配線 + 慣性 (8b) | ×(1b) | ○ | $2^B$ (256) | 77.05% | 77.05% | 逆走は解消するが指数慣性で MSB 凍結 |
| 緩和策 4: Keep-or-Revert 摂動 (8b) | ○ | ○ | $2^B$ (256) | 29.37% | 22.56% | 多層同時摂動の信用割り当てノイズで停滞 |
| **提案: SR-ULP (`FP8Linear` + 1b Gate)** | ワード単位 | **1-ULP** | **256 (対数)** | **96.60%** | **96.43%** | **1 B/param・追加状態 0 B で線形層超え** |

---

## 5. 実践ガイド：用途別モード選択と適用範囲（Mode Selection & Limitations）

1. **極限省メモリ・エッジ学習・MLP / アダプタ微調整（`1.00 B/param`・追加状態 `0 B`）**：
   - `SRULPOptimizer(..., float_dtype="fp8")`（MLP や凍結バックボーン上の PEFT / LoRA / 線形アダプタでは Stateless Sign-DFA、系列モデルでは `parallel_mode="streaming_block_local"` または `skip_sdfa`）。勾配テンソルもオプティマイザ状態も 0 B で、推論とほぼ同一のメモリフットプリントで学習できる。
2. **大規模 Transformer / 1B+ LLM 事前学習・本格 Fine-Tuning（`1.03〜1.87 B/param`）**：
   - メモリ最優先（`~1.03 B/param`）なら `Sketch-APOLLO (FP8)`（`channel_adapt_mode="sketch_apollo"`）、`BP + AdamW` や `BP + APOLLO` を上回る到達 PPL を狙うなら `4-Pillar SR-ULP + APOLLO (FP8, BF16-SR moment)`（`~1.87 B/param`）を推奨。
3. **現時点の限界と対象アーキテクチャ（Suite E の知見）**：
   - 空間畳み込み層のみで構成される深い CNN（`ResNet-18` スクラッチ CIFAR-100 等）に対して純粋な固定ランダム射影（DFA/SDFA）を直接適用すると、空間共有重みの勾配整列が不足し精度が伸びにくい（Suite E 参照）。一方、現代の主流アーキテクチャである **Transformer（GPT-NeoX / Pythia / Llama SwiGLU+RoPE）、ViT、MLP-Mixer、ResMLP、および事前学習済みバックボーン上の PEFT アダプタ** はすべて `Linear` / `Embedding` 層を中核としており、本ライブラリの融合 Metal / Triton / FP8 Tensor Core カーネルの恩恵を直接受けられる。

---

## 6. リポジトリ構成と再現コマンド（Repository Structure & Reproduction）

### ディレクトリ構成

- [src/gray_ap/](./src/gray_ap) — コアライブラリ（`pip` / `uv` インストール対象）
  - [float_ap.py](./src/gray_ap/float_ap.py): `SRULPOptimizer` / `FloatBitAPOptimizer`、`FP8Linear`、`FP8Embedding`、順序整数全単射、4-Pillar / Skip-SDFA / TD-NDFA 学習エンジン
  - [apollo_core.py](./src/gray_ap/apollo_core.py): 正準 APOLLO 低ランク射影・Fira ノルムリミッタ・`BF16-SR` 不偏確率的丸めコア
  - [kernels/](./src/gray_ap/kernels): マルチバックエンド融合カーネル（[metal.py](./src/gray_ap/kernels/metal.py), [cuda_triton.py](./src/gray_ap/kernels/cuda_triton.py), [dispatcher.py](./src/gray_ap/kernels/dispatcher.py), [cpu_c/](./src/gray_ap/kernels/cpu_c)）
  - [layers.py](./src/gray_ap/layers.py) / [models.py](./src/gray_ap/models.py): `convert_to_fp8`, `CausalTransformer`, `VisionTransformer`, `MLPMixer`, `ResMLP`, `MinGRU`, `LeakyRNN`
  - [ndfa.py](./src/gray_ap/ndfa.py): 非線形サロゲートフィードバック（NDFA / TD-NDFA）および Subspace Rademacher 射影
  - [packed_ap.py](./src/gray_ap/packed_ap.py) / [bool_ap.py](./src/gray_ap/bool_ap.py) / [codec.py](./src/gray_ap/codec.py): 表現トリレンマ検証用ビットパック・ブール・Gray 符号オプティマイザ
  - [telemetry.py](./src/gray_ap/telemetry.py): 厳密メモリ内訳・同一状態 6 指標整列プローブ・CKA・Hessian 鋭さ・Apple Silicon 電力計
- [experiments/](./experiments) — 全ベンチマーク実行・HTML レポート・SVG 図表生成スクリプト群
- [results/](./results) — 計測済み JSON データ、インタラクティブ HTML レポート、SVG ベクター図表（[figures_1b/](./results/figures_1b), [figures/](./results/figures), [colab_cuda/](./results/colab_cuda)）
- [colab/](./colab) — Google Colab NVIDIA CUDA セットアップ & 統合ノートブック
- [tests/](./tests) — 全 631 件の単体・数値整合性・バックエンド互換テストスイート

### 主要ベンチマークの再現コマンド

```bash
# 1. 依存関係の同期と全テストスイート（631 件）の検証
uv sync
uv run pytest -q

# 2. 1B LLM FineWeb-Edu 事前学習ベンチマーク & レポート生成（MPS / CUDA 自動対応）
uv run python experiments/benchmark_fineweb_edu_1b.py --profile standard
uv run python experiments/generate_fineweb_edu_1b_report.py

# 3. 33 手法・7 軸厳密評価ベンチマーク & 12 図表レポート生成
uv run python experiments/benchmark_rigorous_evaluation.py --profile standard
uv run python experiments/generate_rigorous_report.py

# 4. 論文ギャップ補完ベンチマーク（Suites A〜F: 信用割り当て分解・5シード有意差・深さ64層・5×4行列）
uv run python experiments/benchmark_paper_gaps.py

# 5. EleutherAI Pythia (14M〜410M) スクラッチ / Fine-Tuning / モデルスケーリング
uv run python experiments/benchmark_pythia_llm.py
uv run python experiments/generate_pythia_report.py

# 6. Route A (MNIST / Fashion-MNIST / CIFAR-10 × 3 seeds + 87.15M OOM 壁) & Beyond-MNIST
uv run python experiments/benchmark_route_a.py
uv run python experiments/benchmark_beyond_mnist.py
uv run python experiments/benchmark_ablation_3x3.py
```

---

## 7. 参考文献（References）

1. A. Nøkland, "Direct Feedback Alignment Provides Learning in Deep Neural Networks," *NeurIPS*, 2016.
2. C. Frenkel, M. Lefebvre, and D. Bol, "Learning Without Feedback: Fixed Random Learning Signals Allow for Feedforward Training of Deep Neural Networks (DRTP)," *Frontiers in Neuroscience*, 2021.
3. S. Malladi et al., "Fine-Tuning Language Models with Just Forward Passes (MeZO)," *NeurIPS*, 2023.
4. tsukushi-gate, "Griffith: Logic Gate Neural Network and Akiho Propagation (AP)," GitHub repository, 2025.
5. J. Song et al., "PocketNN: Integer-only Training and Inference of Neural Networks via Direct Feedback Alignment," *arXiv:2207.02058*, 2022.
6. K. Helwegen et al., "Latent Weights Do Not Exist: Rethinking Binarized Neural Network Optimization (Bop)," *NeurIPS*, 2019.
7. S. Gupta et al., "Deep Learning with Limited Numerical Precision," *ICML*, 2015.
8. P. Micikevicius et al., "FP8 Formats for Deep Learning," *arXiv:2209.05433*, 2022.
9. G. Hinton, "The Forward-Forward Algorithm: Some Preliminary Investigations," *arXiv:2212.13345*, 2022.
10. J. Zhao et al., "GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection," *ICML*, 2024.
11. H. Zhu et al., "APOLLO: SGD-like Memory, AdamW-level Performance," *MLSys*, 2025 (*arXiv:2412.05270*).
12. K. Lv et al., "Full Parameter Fine-tuning for Large Language Models with Limited Resources (LOMO)," *ACL*, 2024.
