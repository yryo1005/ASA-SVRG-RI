# Report 001：論文 Fig. 1（Mushroom，$`\rho = 298.4`$）の再現ノートブック

## 1. 実施内容
論文の Fig. 1 を PyTorch で再現する，Google Colab 上で単体実行できるノートブック `ex001_fig1_mushroom.ipynb` を作成し，ローカル環境（`.venv_pytorch`，torch 2.11.0，CPU）で全試行を実行した．
書き方は `学習班_2026_08.ipynb` に揃え，`set_seed`，`load_dataloader`，`load_model`，`loss_func`，`metrics_func`，`iteration`，`epoch`，`train` と，`torch.optim.Optimizer` を継承した最適化手法のクラス（`closure` を受け取る `step`）で構成した．
`ASA-SVRG/` のプログラムは import していない．

ノートブックの構成は以下である．

| セル | 内容 |
| :--- | :--- |
| 冒頭のマークダウン | データ，モデル，目的関数，比較手法，ハイパーパラメータ（シードごとの $`L`$，$`\lambda`$，$`\eta`$，$`f({\mathbf w}^*)`$ の表），評価指標，実行時間の目安 |
| 定数 | `SEED_TO_CONSTANTS`（論文の実験記録の $`L`$，$`\lambda`$，$`f({\mathbf w}^*)`$），$`\eta = 0.99/(3L)`$ |
| データ | Mushroom のダウンロード，順序符号化，層化した 9:1 分割，標準化．random reshuffling は `shuffle=True`，独立一様サンプリングは `RandomSampler(replacement=True)` |
| モデル | `nn.Linear(22, 1)`（float64）．正則化係数をモデルに持たせ，`l2_regularization` で $`\frac{\lambda}{2}(\|{\mathbf w}\|^2 + b^2)`$ を計算する |
| 最適化手法 | `VarianceReducedOptimizer`（補正勾配による更新の共通部分）と，その子クラス `SVRG`，`NFGSVRG`，`ASASVRG`．SGD は `torch.optim.SGD` |
| 学習 | 40試行（2サンプリング × 4手法 × 5シード）．結果は `outputs/ex001_fig1_mushroom/{サンプリング}/{手法}/{学習率}_{バッチサイズ}/{seed}/` に `log.json`，`config.json`，`model.pth` として保存し，保存済みの試行は飛ばす |
| 可視化・照合 | Fig. 1 の (A)〜(C) を `figures/ex001_fig1_mushroom/fig1_mushroom_rho298p4.{png,pdf}` に保存し，Table VI，VII に相当する値を表示する |

## 2. 実験条件
論文 4.1 節と同じである．
L2 正則化付きロジスティック回帰（重みと切片の両方を正則化），ミニバッチサイズ1，内側ループ長 $`K = N_{\mathrm{train}} = 7311`$，学習率 $`\eta = 0.99/(3L)`$，seed 0〜4，SVRG 系はいずれも reset（$`{\mathbf w}_s^0 \leftarrow {\mathbf z}_s`$），SVRG と NFG-SVRG のスナップショットは random とした．
$`L`$，$`\lambda`$，$`f({\mathbf w}^*)`$ は `ASA-SVRG/results/mushroom/*/config.json` の値を定数として与え，再計算していない．
論文の実験は100外側ループであるが，Fig. 1 の範囲（$`\#\mathrm{grad}/N \le 31`$）に合わせ，SGD は31，SVRG は10，NFG-SVRG と ASA-SVRG は15エポックで打ち切った．

## 3. 結果

![Fig. 1 の再現](../figures/ex001_fig1_mushroom/fig1_mushroom_rho298p4.png)

### 3.1 論文の記録との一致の確認
学習前（0エポック目）の目的関数誤差（seed 0 で $`0.264372\ldots`$），検証用データの正解率（$`0.50062`$），近似誤差 $`\|{\mathbf e}_0\|^2`$（$`0.72706`$）は，論文の実験記録と有効数字12桁以上で一致した．
したがって，データの分割，標準化，パラメータの初期値，$`\lambda`$，$`f({\mathbf w}^*)`$ は論文の実験と同一である．
1エポック目以降の値が記録と一致しないのは，データの並べ替えと一様サンプリングの乱数を，元のプログラムの NumPy ではなく PyTorch の `DataLoader` で生成しているためであり，値の桁は一致している．

### 3.2 図の比較
3つのグラフはいずれも論文の Fig. 1 と同じ傾向を示した．

- (A) random reshuffling では，ASA-SVRG が最も速く目的関数誤差を丸め誤差の水準（$`10^{-16}`$）まで下げ，SVRG，NFG-SVRG の順に続いた．SGD は $`10^{-2}`$ 付近で停滞した．独立一様サンプリングでは，NFG-SVRG と ASA-SVRG が $`10^{-4}`$ 付近で停滞し，SVRG は random reshuffling と同様に収束した．
- (B) NFG-SVRG と ASA-SVRG は最初の外側ループで $`{\mathbf g}_0 = {\mathbf 0}`$ のため更新されず，$`\#\mathrm{grad}/N = 2`$ まで正解率が約0.53に留まり，その後は全手法が約0.89になった．
- (C) random reshuffling では ASA-SVRG の近似誤差が NFG-SVRG より数桁小さく，$`10^{-29}`$ 付近まで下がった．独立一様サンプリングでは，両手法とも $`10^{-4}`$ 付近で一定となった．

### 3.3 数値の比較
random reshuffling で目的関数誤差が初めて $`10^{-12}`$ 以下になる $`\#\mathrm{grad}/N`$（5シードの平均 ± 標準誤差）を論文の Table VI と比べる．

| 手法 | 本ノートブック | 論文（Table VI） |
| :--- | :---: | :---: |
| SVRG（random，reset） | 19.8 ± 1.2 | 19.2 ± 0.7 |
| NFG-SVRG（random，reset） | 24.8 ± 0.8 | 25.2 ± 0.8 |
| ASA-SVRG（reset） | 11.2 ± 0.5 | 11.6 ± 0.4 |

独立一様サンプリングの誤差床 [$`\times 10^{-4}`$] を Table VII と比べる．本ノートブックは31以下で打ち切るため，最後の5つの評価点の平均であり，論文は最後の20外側ループの平均である．

| 手法 | 目的関数誤差（本／論文） | 近似誤差（本／論文） |
| :--- | :---: | :---: |
| SGD | 77.19 ± 1.79 ／ 85.1 ± 4.0 | — |
| NFG-SVRG（random，reset） | 1.64 ± 0.18 ／ 1.76 ± 0.05 | 4.20 ± 0.47 ／ 4.42 ± 0.20 |
| ASA-SVRG（reset） | 1.58 ± 0.15 ／ 1.68 ± 0.05 | 4.11 ± 0.40 ／ 4.43 ± 0.18 |

いずれも標準誤差の2倍程度以内で論文の値と一致した．
誤差床の差は，平均をとる評価点の数（5と20）とサンプリングの乱数系列の違いで説明できる範囲である．

### 3.4 実行時間
1エポックは CPU で SGD 約3.3秒，SVRG 系約6秒であり，40試行を逐次実行した場合の CPU 時間は約67分であった．
ローカルでの検証では40試行を並列に実行した（各試行は乱数を自身で固定するため，逐次実行と同じ結果になる）．
Colab では1時間〜1時間半程度と見込まれ，`SEEDS = [0]` とすれば約1/5になる．

## 4. 未解決の論点と次の候補
- Colab 上での実行は未確認である（ローカルの Python 3.12，torch 2.11.0 で確認した）．Colab で一度実行し，データのダウンロードと実行時間を確認する必要がある．
- 本ノートブックの乱数系列は元のプログラムと異なるため，1エポック目以降の値は記録とビット単位では一致しない．ビット単位の一致が必要であれば，添字の列を `np.random.default_rng(seed)` で生成する `Sampler` を作る必要がある．
- 次の候補は Fig. 2（CIFAR-10，AlexNet，ミニバッチ128）の再現である．GPU が必要であり，SVRG 系の最適化手法のクラスは本ノートブックのものを流用できる．
