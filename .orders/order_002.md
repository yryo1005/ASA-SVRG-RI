# Order 002

## ユーザーの指示（原文）
論文の記述との照合、は今後不要です
@ex001_fig1_mushroom.ipynb と同じ感じでFig2を実装してください

## 指示の解釈
- 「論文の記述との照合」の節（Table VI，VII に相当する値の表示）は今後のノートブックに含めない．`ex001_fig1_mushroom.ipynb` からも同節を削除する．
- 論文の Fig. 2（CIFAR-10，ミニバッチサイズ128）を再現する，Colab で単体実行できるノートブック `ex002_fig2_cifar10.ipynb` を，`ex001_fig1_mushroom.ipynb` と同じ構成（冒頭のマークダウンに実験条件，`set_seed`，`load_dataloader`，`load_model`，`loss_func`，`metrics_func`，SVRG 系の `torch.optim.Optimizer`，`iteration`，`epoch`，`train`，可視化）で作る．
- 実験条件は論文 4.2 節に従う．AlexNet を CIFAR-10 向けに縮小し各畳み込み層の直後に LayerNorm を置いたモデル（`学習班_2026_08.ipynb` の `AlexNetCIFARLayerNorm` と同じ），L2 正則化（畳み込み層・全結合層の重み，$`\lambda = 5 \times 10^{-4}`$）付き交差エントロピー，ミニバッチサイズ128，$`\eta = 10^{-3}`$，データ拡張なし，5シード，$`\#\mathrm{grad}/N \le 90`$．
- 手法は SGD，SVRG（final），NFG-SVRG（final），ASA-SVRG（reset），ASA-SVRG（continue）の5構成とする．
- 学習に時間がかかるため，Colab の実行が途中で切れても再開できるよう，結果を Google ドライブに保存する選択肢を設ける．
