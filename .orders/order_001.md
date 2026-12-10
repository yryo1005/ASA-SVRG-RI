# Order 001

## ユーザーの指示（原文）
@ASA-SVRG_revised_clean.pdf これが論文本文
@ASA-SVRG これが論文用のプログラム
@学習班_2026_08.ipynb これが後輩にPyTorchの使用方法を説明するためのipynb

論文の各図を再現実装するプログラムを @学習班_2026_08.ipynb と同じようにColabで動作するipynbとして実装してください
まずは Fig. 1: Results on the Mushroom dataset (𝜌 = 298.4) を再現実装するプログラムを書きます

なお@ASA-SVRGではPyTorchは使用していませんが、作成するプログラムではPyTorchを使用してください
また、リプシッツ定数や正則化係数などは再計算せず論文の値で良いです

データ、モデル、目的関数、ハイパーパラメータをipynbの上部にコメントで書いてください

## 指示の解釈
- 成果物は，論文の図1（Mushroom，$`\rho = 298.4`$）を再現する，Google Colab上で単体実行できる1つのノートブックである．論文の各図の再現は今後順に依頼されるため，本orderでは図1のみを対象とする．
- `学習班_2026_08.ipynb` と同じ書き方（`set_seed`，`load_dataloader`，`load_model`，`loss_func`，`metrics_func`，`iteration`，`epoch`，`train`，`torch.optim.Optimizer` を継承した最適化手法のクラスと `closure`）に揃える．
- PyTorchの `Dataset`・`DataLoader`・`nn.Module`・自動微分・`torch.optim.Optimizer` を用いて実装する．`ASA-SVRG/` のプログラムは import しない（Colabで単体実行するため）．
- 平滑性定数 $`L`$，正則化係数 $`\lambda`$ はシードごとに論文の実験記録（`ASA-SVRG/results/mushroom/*/config.json`．論文本文の $`L = 31.44`$〜$`32.89`$，$`\lambda = 0.916`$〜$`0.958`$ に対応する値）を定数として書き込み，再計算しない．学習率は論文どおり $`\eta = 0.99/(3L)`$ とする．最適値 $`f({\mathbf w}^*)`$ も同じ記録の値を用いる（「など」に含まれると解釈した）．
- 図1は SGD，SVRG（random，reset），NFG-SVRG（random，reset），ASA-SVRG（reset）を，random reshuffling（実線）と独立一様サンプリング（破線）で比べる．5シードの平均と標準誤差，横軸 $`\#\mathrm{grad}/N \le 31`$．
- データ，モデル，目的関数，ハイパーパラメータはノートブック冒頭のマークダウンのセルに記述する．
- 教材のノートブックとして扱うため，`ai-learn-kit/curriculum.md` の「6. ai-dev-kit の規約との関係」に従い，`programs/` への分割，`machine_learning_utils.py` の import，マルチプロセス化は行わない．
