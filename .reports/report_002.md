# Report 002：論文 Fig. 2（CIFAR-10，ミニバッチサイズ128）の再現ノートブック

## 1. 実施内容
`ex001_fig1_mushroom.ipynb` と同じ構成で，論文の Fig. 2 を PyTorch で再現するノートブック `ex002_fig2_cifar10.ipynb` を作成し，ローカル環境（`.venv_pytorch`，torch 2.11.0，RTX PRO 6000）で全試行を実行した．
指示に従い，`ex001_fig1_mushroom.ipynb` の論文の記録との照合の節は削除した（生成スクリプトからも削除した）．

| セル | 内容 |
| :--- | :--- |
| 冒頭のマークダウン | データ，モデル，目的関数，比較手法，ハイパーパラメータ，評価指標，実行時間の目安，Google Drive への保存の説明 |
| 定数 | `USE_GOOGLE_DRIVE`（True で `/content/drive/MyDrive/ASA-SVRG-reproduction` に保存し，中断後に再開できる），出力先，デバイス |
| データ | CIFAR-10 を平均・標準偏差で正規化し（データ拡張なし），GPU 上に置いた `TensorBatchDataset` と `BatchSampler(RandomSampler)` で高速に読み込む |
| モデル | `AlexNetCIFARLayerNorm`（畳み込み層の後に `LayerNorm2d`） |
| 目的関数 | 交差エントロピー ＋ $`\frac{\lambda}{2}\sum_l \|{\mathbf W}_l\|^2`$（$`\lambda = 5 \times 10^{-4}`$，畳み込み層と全結合層の重みのみ） |
| 最適化手法 | `VarianceReducedOptimizer` と子クラス `SVRG`，`NFGSVRG`，`ASASVRG`（reset／continue）．SGD は `torch.optim.SGD` |
| 学習 | 25試行（5手法 × 5シード）．$`\#\mathrm{grad}/N \le 90`$ まで（SGD 90，SVRG 30，NFG-SVRG・ASA-SVRG 45エポック）．結果は `outputs/ex002_fig2_cifar10/{手法}/{学習率}_{バッチサイズ}/{seed}/` に保存し，保存済みの試行は飛ばす |
| 可視化 | (A) 訓練損失，(B) テスト正解率，(C) 近似誤差 $`\|{\mathbf e}_s\|^2`$ を `figures/ex002_fig2_cifar10/fig2_cifar10_bs128.{png,pdf}` に保存する |

## 2. 実験条件
ミニバッチサイズ128，内側ループ長 $`K = 391`$（1エポック），学習率 $`10^{-3}`$，seed 0〜4．
SVRG と NFG-SVRG のスナップショットは final，内側ループの開始点は reset とした．
ASA-SVRG は reset と continue の両方を実行した．

## 3. 結果

![Fig. 2 の再現](../figures/ex002_fig2_cifar10/fig2_cifar10_bs128.png)

最終評価点（$`\#\mathrm{grad}/N = 90`$）の5シード平均は以下である．

| 手法 | 訓練損失 | テスト正解率 |
| :--- | :---: | :---: |
| SGD | 0.233 | 0.763 |
| SVRG（final，reset） | 0.710 | 0.732 |
| NFG-SVRG（final，reset） | 2.483 | 0.184 |
| ASA-SVRG（reset） | 0.885 | 0.712 |
| ASA-SVRG（continue） | 0.389 | 0.754 |

論文の Fig. 2 と同じ傾向を示した．
SVRG 系では ASA-SVRG（continue）の訓練損失が最も小さく，SVRG，ASA-SVRG（reset）が続く．
NFG-SVRG は $`\#\mathrm{grad}/N \approx 10`$ で近似誤差が $`10^2`$ 程度に増えて発散し，正解率は約0.2に留まった．
ASA-SVRG の近似誤差は両方とも $`10^{-1}`$ 付近で安定した．

## 4. 実行時間
1試行は RTX PRO 6000 で7〜9分程度（ASA-SVRG 1エポック約9.4秒，SGD 約4.0秒，全勾配の計算約1.9秒），VRAM は約2.8 GiB であった．
ローカルでは25試行を10並列で実行した（約1時間）．
Colab の T4 GPU では数倍かかると見込まれるため，`USE_GOOGLE_DRIVE = True` で途中結果を保存するか，`SEEDS = [0]` とする．

## 5. 未解決の論点と次の候補
- Colab 上での実行は未確認である．
- 次の候補は論文の残りの図（ミニバッチサイズを変えた CIFAR-10 の実験など）の再現である．
