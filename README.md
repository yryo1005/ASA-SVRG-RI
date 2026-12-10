# ASA-SVRG-RI

論文「Averaged Snapshots and Approximated Full Gradients for the Stochastic Variance-Reduced Gradient Method」（`ASA-SVRG_revised_clean.pdf`）の各図を，PyTorch で再現するノートブック集である．
各ノートブックは1ファイルで完結しており，Google Colab にアップロードして上から順に実行すれば，データのダウンロードから学習，図の描画までが完了する．

## ノートブックの一覧

| ノートブック | 再現する図 | データ | モデル | GPU | 試行数 | 実行時間の目安 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| [`ex001_fig1_mushroom.ipynb`](ex001_fig1_mushroom.ipynb) | Fig. 1（Mushroom，$`\rho = 298.4`$） | Mushroom | ロジスティック回帰 | 不要 | 40 | CPU で1〜1.5時間 |
| [`ex002_fig2_cifar10.ipynb`](ex002_fig2_cifar10.ipynb) | Fig. 2（CIFAR-10，ミニバッチサイズ128） | CIFAR-10 | AlexNet（LayerNorm） | 必要 | 25 | RTX PRO 6000 で約3.5時間（T4 はその数倍） |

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

[`ex001_fig1_mushroom.ipynb`](ex001_fig1_mushroom.ipynb)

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

[`ex002_fig2_cifar10.ipynb`](ex002_fig2_cifar10.ipynb)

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

## 共通の仕様
- 横軸は学習データ数で割った勾配の計算回数 $`\#\mathrm{grad}/N`$ である．SVRG 系はスナップショット $`{\mathbf z}_s`$，SGD は各エポックの最後のパラメータで評価する．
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
