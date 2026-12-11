# ASA-SVRG-RI

論文「Averaged Snapshots and Approximated Full Gradients for the Stochastic Variance-Reduced Gradient Method」（`ASA-SVRG_revised_clean.pdf`）の各図を，PyTorch で再現するノートブック集である．
各ノートブックは1ファイルで完結しており，一覧表の「Open in Colab」ボタンから Google Colab で開いて上から順に実行すれば，データのダウンロードから学習，図の描画までが完了する．

## ノートブックの一覧

| ノートブック | Colab | 再現する図 | データ | モデル | GPU | 試行数 | 実行時間の目安 |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| [`ex001_fig1_mushroom.ipynb`](ex001_fig1_mushroom.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yryo1005/ASA-SVRG-RI/blob/main/ex001_fig1_mushroom.ipynb) | Fig. 1（Mushroom，$`\rho = 298.4`$） | Mushroom | ロジスティック回帰 | 不要 | 40 | CPU で1〜1.5時間 |
| [`ex002_fig2_cifar10.ipynb`](ex002_fig2_cifar10.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yryo1005/ASA-SVRG-RI/blob/main/ex002_fig2_cifar10.ipynb) | Fig. 2（CIFAR-10，ミニバッチサイズ128） | CIFAR-10 | AlexNet（LayerNorm） | 必要 | 25 | RTX PRO 6000 で約3.5時間（T4 はその数倍） |
| [`ex003_fig3_imagewoof.ipynb`](ex003_fig3_imagewoof.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yryo1005/ASA-SVRG-RI/blob/main/ex003_fig3_imagewoof.ipynb) | Fig. 3（ImageWoof，ミニバッチサイズ128，横軸は実時間） | ImageWoof | ResNet18（LayerNorm） | 必要 | 25 | RTX PRO 6000 で約9時間（T4 は数十時間） |
| [`ex004_figB1_a9a_mse.ipynb`](ex004_figB1_a9a_mse.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yryo1005/ASA-SVRG-RI/blob/main/ex004_figB1_a9a_mse.ipynb) | Fig. B-1（a9a，MSE 損失） | a9a | シグモイド＋最小二乗回帰 | 不要 | 25 | CPU で約3時間 |
| [`ex005_figB2_a9a_bce.ipynb`](ex005_figB2_a9a_bce.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yryo1005/ASA-SVRG-RI/blob/main/ex005_figB2_a9a_bce.ipynb) | Fig. B-2（a9a，BCE 損失） | a9a | ロジスティック回帰 | 不要 | 40 | CPU で約5時間 |

いずれのノートブックも，`SEEDS = [0]` とすれば約1/5の時間で動作を確かめられる．

## 比較手法
全ノートブックで共通である．
SVRG 系の手法は，補正勾配 $`{\mathbf v} = \nabla f_B({\mathbf w}) - \nabla f_B({\mathbf z}_s) + {\mathbf g}_s`$ で内側ループを更新し，スナップショット $`{\mathbf z}_{s+1}`$ と全勾配の推定値 $`{\mathbf g}_{s+1}`$ の決め方が異なる．

| 手法 | スナップショット $`{\mathbf z}_{s+1}`$ | 全勾配の推定値 $`{\mathbf g}_{s+1}`$ | 1エポックの $`\#\mathrm{grad}/N`$ |
| :--- | :--- | :--- | :---: |
| SGD | — | — | 1 |
| SVRG | 内側ループのパラメータから選ぶ（random または final） | 全勾配 $`\nabla f({\mathbf z}_{s+1})`$ | 3 |
| NFG-SVRG | 内側ループのパラメータから選ぶ（random または final） | 内側ループの確率的勾配の平均 | 2 |
| ASA-SVRG（提案手法） | 内側ループのパラメータの平均 | 内側ループの確率的勾配の平均 | 2 |

内側ループの開始点は，reset が $`{\mathbf w}_s^0 \leftarrow {\mathbf z}_s`$，continue が前の内側ループの最後のパラメータである．

## ex001：Fig. 1（Mushroom，$`\rho = 298.4`$）

[`ex001_fig1_mushroom.ipynb`](ex001_fig1_mushroom.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yryo1005/ASA-SVRG-RI/blob/main/ex001_fig1_mushroom.ipynb)

| 項目 | 条件 |
| :--- | :--- |
| データ | UCI Mushroom（8124サンプル，22個のカテゴリ変数，二値分類）．順序符号化，ラベル比を保った 9:1 分割（$`N_{\mathrm{train}} = 7311`$，$`N_{\mathrm{test}} = 813`$），標準化 |
| モデル | ロジスティック回帰（`nn.Linear(22, 1)`，`torch.float64`） |
| 目的関数 | 二値交差エントロピー ＋ $`\frac{\lambda}{2}(\|{\mathbf w}\|^2 + b^2)`$（強凸） |
| 正則化係数 $`\lambda`$ | $`3 \times 10^{-2} L_0`$（シードごとに論文の値を定数で与える） |
| 学習率 $`\eta`$ | $`0.99/(3L)`$（$`\rho = 298.4`$ に対応，$`L`$ は論文の値） |
| ミニバッチサイズ | 1 |
| 内側ループ長 $`K`$ | $`N_{\mathrm{train}} = 7311`$ |
| サンプリング | random reshuffling，独立一様サンプリング |
| 手法 | SGD，SVRG（random，reset），NFG-SVRG（random，reset），ASA-SVRG（reset） |
| seed | 0〜4 |
| 勾配の計算回数 | $`\#\mathrm{grad}/N \le 31`$ |
| 評価指標 | (A) 目的関数誤差 $`f({\mathbf z}_s) - f({\mathbf w}^*)`$，(B) テスト正解率，(C) 近似誤差 $`\|{\mathbf g}_s - \nabla f({\mathbf z}_s)\|^2`$ |
| 出力 | `outputs/ex001_fig1_mushroom/`，`figures/ex001_fig1_mushroom/fig1_mushroom_rho298p4.{png,pdf}` |

![Fig. 1 の再現](figures/ex001_fig1_mushroom/fig1_mushroom_rho298p4.png)

## ex002：Fig. 2（CIFAR-10，ミニバッチサイズ128）

[`ex002_fig2_cifar10.ipynb`](ex002_fig2_cifar10.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yryo1005/ASA-SVRG-RI/blob/main/ex002_fig2_cifar10.ipynb)

| 項目 | 条件 |
| :--- | :--- |
| データ | CIFAR-10（$`N_{\mathrm{train}} = 50000`$，$`N_{\mathrm{test}} = 10000`$）．チャネルごとの平均・標準偏差で標準化，データ拡張なし |
| モデル | CIFAR-10 向けに縮小した AlexNet（畳み込み層5，全結合層3）．各畳み込み層の直後に LayerNorm，BatchNorm と Dropout は用いない |
| 目的関数 | 多クラス交差エントロピー ＋ $`\frac{\lambda}{2}\sum_l \|{\mathbf W}_l\|^2`$（畳み込み層と全結合層の重みのみ，非凸） |
| 正則化係数 $`\lambda`$ | $`5 \times 10^{-4}`$ |
| 学習率 $`\eta`$ | $`1 \times 10^{-3}`$ |
| ミニバッチサイズ | 128 |
| 内側ループ長 $`K`$ | 391（1エポック） |
| サンプリング | random reshuffling |
| 手法 | SGD，SVRG（final），NFG-SVRG（final），ASA-SVRG（reset），ASA-SVRG（continue） |
| seed | 0〜4 |
| 勾配の計算回数 | $`\#\mathrm{grad}/N \le 90`$ |
| 評価指標 | (A) 訓練損失 $`f({\mathbf z}_s)`$，(B) テスト正解率，(C) 近似誤差 $`\|{\mathbf g}_s - \nabla f({\mathbf z}_s)\|^2`$ |
| 出力 | `outputs/ex002_fig2_cifar10/`，`figures/ex002_fig2_cifar10/fig2_cifar10_bs128.{png,pdf}` |

`USE_GOOGLE_DRIVE = True` とすると結果を Google ドライブに保存し，Colab のセッションが切れても続きから再開できる．

![Fig. 2 の再現](figures/ex002_fig2_cifar10/fig2_cifar10_bs128.png)

## ex003：Fig. 3（ImageWoof，ミニバッチサイズ128，横軸は実時間）

[`ex003_fig3_imagewoof.ipynb`](ex003_fig3_imagewoof.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yryo1005/ASA-SVRG-RI/blob/main/ex003_fig3_imagewoof.ipynb)

| 項目 | 条件 |
| :--- | :--- |
| データ | ImageWoof（fast.ai の imagewoof2-320，10犬種，$`N_{\mathrm{train}} = 9025`$，$`N_{\mathrm{test}} = 3929`$）．短辺を256画素に縮小，中央の $`224 \times 224`$ 画素を切り出し，学習用データのチャネルごとの平均・標準偏差で標準化，データ拡張なし |
| モデル | torchvision の ResNet18（事前学習なし）．出力層を10クラスにし，全ての BatchNorm を LayerNorm に置き換える |
| 目的関数 | 多クラス交差エントロピー ＋ $`\frac{\lambda}{2}\sum_l \|{\mathbf W}_l\|^2`$（畳み込み層と全結合層の重みのみ，非凸） |
| 正則化係数 $`\lambda`$ | $`5 \times 10^{-4}`$ |
| 学習率 $`\eta`$ | $`1 \times 10^{-3}`$ |
| ミニバッチサイズ | 128 |
| 内側ループ長 $`K`$ | 71（1エポック） |
| サンプリング | random reshuffling |
| 手法 | SGD，SVRG（final），NFG-SVRG（final），ASA-SVRG（reset），ASA-SVRG（continue） |
| seed | 0〜4 |
| 勾配の計算回数 | $`\#\mathrm{grad}/N \le 200`$ |
| 横軸 | 実時間（内側ループの更新と SVRG の全勾配の累積時間．評価の時間は含めない．5シードの平均） |
| 評価指標 | (A) 訓練損失 $`f({\mathbf z}_s)`$，(B) テスト正解率，(C) 近似誤差 $`\|{\mathbf g}_s - \nabla f({\mathbf z}_s)\|^2`$ |
| 出力 | `outputs/ex003_fig3_imagewoof/`，`figures/ex003_fig3_imagewoof/fig3_imagewoof_bs128_walltime.{png,pdf}` |

実時間を正しく測るため，学習中は同じ GPU で他の計算を行わないこと．実時間は GPU の種類によって変わるため，横軸の値は論文と一致しない．

![Fig. 3 の再現](figures/ex003_fig3_imagewoof/fig3_imagewoof_bs128_walltime.png)

## ex004：Fig. B-1（a9a，MSE 損失）

[`ex004_figB1_a9a_mse.ipynb`](ex004_figB1_a9a_mse.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yryo1005/ASA-SVRG-RI/blob/main/ex004_figB1_a9a_mse.ipynb)

先行研究（NFG-SVRG の論文）の付録の実験を再現し，実装が先行研究の結果と整合することを確かめる実験である．

| 項目 | 条件 |
| :--- | :--- |
| データ | LIBSVM の a9a（32561サンプル，123次元の0/1特徴量，二値分類）．ラベル比を保った 9:1 分割（$`N_{\mathrm{train}} = 29304`$，$`N_{\mathrm{test}} = 3257`$），前処理なし |
| モデル | 切片なしの線形結合にシグモイド関数を適用 $`\sigma({\mathbf w}^\top{\mathbf x})`$（`torch.float64`） |
| 目的関数 | 二乗誤差 $`\frac{1}{N}\sum_n (y_n - \sigma({\mathbf w}^\top{\mathbf x}_n))^2`$（正則化なし，非凸） |
| 学習率 $`\eta`$ | $`0.99/(3L) = 1.530030 \times 10^{-1}`$（$`L = 2.1568`$ は論文の値） |
| ミニバッチサイズ | 1 |
| 内側ループ長 $`K`$ | $`N_{\mathrm{train}} = 29304`$ |
| サンプリング | random reshuffling |
| 手法 | SGD，SVRG（final），NFG-SVRG（final），ASA-SVRG（continue），ASA-SVRG（reset） |
| seed | 0〜4 |
| 勾配の計算回数 | $`\#\mathrm{grad}/N \le 31`$ |
| 評価指標 | (A) 全勾配のノルムの2乗 $`\|\nabla f({\mathbf z}_s)\|^2`$，(B) テスト正解率，(C) 近似誤差 $`\|{\mathbf g}_s - \nabla f({\mathbf z}_s)\|^2`$ |
| 出力 | `outputs/ex004_figB1_a9a_mse/`，`figures/ex004_figB1_a9a_mse/figB1_a9a_mse.{png,pdf}` |

![Fig. B-1 の再現](figures/ex004_figB1_a9a_mse/figB1_a9a_mse.png)

## ex005：Fig. B-2（a9a，BCE 損失）

[`ex005_figB2_a9a_bce.ipynb`](ex005_figB2_a9a_bce.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yryo1005/ASA-SVRG-RI/blob/main/ex005_figB2_a9a_bce.ipynb)

Fig. 1 と損失関数・モデル・手法を揃え，データセットだけを a9a に替えた実験である．

| 項目 | 条件 |
| :--- | :--- |
| データ | ex004 と同じ |
| モデル | ロジスティック回帰（`nn.Linear(123, 1)`，`torch.float64`） |
| 目的関数 | 二値交差エントロピー ＋ $`\frac{\lambda}{2}(\|{\mathbf w}\|^2 + b^2)`$（強凸） |
| 正則化係数 $`\lambda`$ | $`0.1125`$（$`= 3 \times 10^{-2} \times 15/4`$） |
| 学習率 $`\eta`$ | $`0.99/(3L) = 8.543689 \times 10^{-2}`$（$`L = 3.8625`$，$`\rho \approx 297.4`$） |
| ミニバッチサイズ | 1 |
| 内側ループ長 $`K`$ | $`N_{\mathrm{train}} = 29304`$ |
| サンプリング | random reshuffling，独立一様サンプリング |
| 手法 | SGD，SVRG（random，reset），NFG-SVRG（random，reset），ASA-SVRG（reset） |
| seed | 0〜4 |
| 勾配の計算回数 | $`\#\mathrm{grad}/N \le 31`$ |
| 評価指標 | (A) 目的関数誤差 $`f({\mathbf z}_s) - f({\mathbf w}^*)`$（$`f({\mathbf w}^*)`$ は論文の値），(B) テスト正解率，(C) 近似誤差 |
| 出力 | `outputs/ex005_figB2_a9a_bce/`，`figures/ex005_figB2_a9a_bce/figB2_a9a_bce.{png,pdf}` |

![Fig. B-2 の再現](figures/ex005_figB2_a9a_bce/figB2_a9a_bce.png)

## 共通の仕様
- 横軸は学習データ数で割った勾配の計算回数 $`\#\mathrm{grad}/N`$ である（Fig. 3 のみ実時間）．SVRG 系はスナップショット $`{\mathbf z}_s`$，SGD は各エポックの最後のパラメータで評価する．
- 線は5シードの平均，帯は標準誤差である．
- 学習結果は `outputs/{ノートブック名}/` に試行ごとに保存し，保存済みの試行は再実行時に飛ばす．作り直す場合は該当するディレクトリを削除する．
- リプシッツ定数や正則化係数などは再計算せず，論文の値を用いる．

## ローカルでの実行
```bash
uv venv .venv_pytorch --python 3.12
uv pip install --python .venv_pytorch/bin/python -r requirements_pytorch.txt --index-strategy unsafe-best-match
.venv_pytorch/bin/python -m ipykernel install --user --name venv_pytorch --display-name "Python (.venv_pytorch)"
.venv_pytorch/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 ex001_fig1_mushroom.ipynb
```

リポジトリの構成と実装の詳細は [document.md](document.md) を参照のこと．
