# ASA-SVRG-RI

論文「Averaged Snapshots and Approximated Full Gradients for the Stochastic Variance-Reduced Gradient Method」（`ASA-SVRG_revised_clean.pdf`）の各図を，PyTorch を用いて Google Colab で単体実行できるノートブックとして再現するプロジェクトである．

## ディレクトリとファイル
| パス | 役割 |
| :--- | :--- |
| `README.md` | ノートブックと実験条件の対応の一覧（リポジトリの入口） |
| `ASA-SVRG_revised_clean.pdf` | 論文本文（Git 管理外） |
| `ASA-SVRG/` | 論文の実験プログラムと全試行の結果（`results/`）．再現ノートブックは import せず，定数（$`L`$，$`\lambda`$，$`f({\mathbf w}^*)`$）の出典としてのみ用いる（Git 管理外） |
| `学習班_2026_08.ipynb` | PyTorch の使い方の説明用ノートブック．再現ノートブックの書き方の手本（Git 管理外） |
| `ex001_fig1_mushroom.ipynb` | 論文 Fig. 1（Mushroom，$`\rho = 298.4`$）の再現 |
| `ex002_fig2_cifar10.ipynb` | 論文 Fig. 2（CIFAR-10，AlexNet，ミニバッチサイズ128）の再現（GPU が必要） |
| `ex003_fig3_imagewoof.ipynb` | 論文 Fig. 3（ImageWoof，ResNet18，ミニバッチサイズ128，横軸は実時間）の再現（GPU が必要） |
| `ex004_figB1_a9a_mse.ipynb` | 論文 Fig. B-1（a9a，MSE 損失）の再現 |
| `ex005_figB2_a9a_bce.ipynb` | 論文 Fig. B-2（a9a，BCE 損失）の再現 |
| `datasets/` | ノートブックがダウンロードするデータ（Git 管理外） |
| `outputs/ex00*/` | 各試行の `log.json`，`config.json`，`model.pth`（Git 管理外） |
| `figures/ex00*/` | 再現した図（PNG，PDF） |
| `.orders/`，`.reports/` | 作業の指示と報告（Git 管理外） |
| `requirements_pytorch.txt` | ローカル実行用の仮想環境 `.venv_pytorch` のライブラリ |

## ノートブックの構成
各ノートブックは1ファイルで完結し，以下の関数・クラスで構成する．

```mermaid
graph TD
    A[load_dataloader] --> T[train]
    B[load_model] --> T
    O[make_optimizer: SGD / SVRG / NFGSVRG / ASASVRG] --> T
    T --> E[epoch]
    E --> I[iteration]
    I --> L[loss_func]
    I --> M[metrics_func]
    I -->|closure| S[VarianceReducedOptimizer.step]
    T --> G[log_metrics]
    G --> E
    G --> X[approximation_error] --> F[compute_full_gradient]
    T --> R[ResultLogger: log.json]
    R --> P[plot_panel: 各図]
```

SVRG 系の最適化手法は `VarianceReducedOptimizer` が補正勾配 $`{\mathbf v} = \nabla f_n({\mathbf w}) - \nabla f_n({\mathbf z}_s) + {\mathbf g}_s`$ による更新を担い，子クラスが `record`（内側ループの各ステップの記録）と `end_epoch`（$`{\mathbf z}_{s+1}`$，$`{\mathbf g}_{s+1}`$ の決定）を定める．

## 実行方法
Google Colab ではノートブックをアップロードし，上から順に実行する（ex001，ex004，ex005 は GPU 不要，ex002 と ex003 は GPU ランタイムが必要）．ex002 と ex003 は時間がかかるため，`USE_GOOGLE_DRIVE = True` とすると結果を Google Drive に保存し，中断後に続きから再開できる．
ローカルでは以下で環境を作り，Jupyter のカーネル「Python (.venv_pytorch)」で実行する．

```bash
uv venv .venv_pytorch --python 3.12
uv pip install --python .venv_pytorch/bin/python -r requirements_pytorch.txt --index-strategy unsafe-best-match
.venv_pytorch/bin/python -m ipykernel install --user --name venv_pytorch --display-name "Python (.venv_pytorch)"
.venv_pytorch/bin/jupyter nbconvert --to notebook --execute --inplace ex001_fig1_mushroom.ipynb
.venv_pytorch/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 ex002_fig2_cifar10.ipynb
```

保存済みの試行（`log.json` がある条件）は飛ばすため，結果を作り直す場合は `outputs/` の該当するディレクトリを削除する．

## Git 管理上の注意
`datasets/`，`outputs/`，`.venv_*/`，`tokens.json` は `.gitignore` で除外している．
再現に関係しないファイル（`.ai/` のサブモジュールと `.gitmodules`，`.orders/`，`.reports/`，`.logs/`，`.vscode/`，`AGENTS.md`，`CLAUDE.md`，`ASA-SVRG/`，論文の PDF，`学習班_2026_08.ipynb`）も `.gitignore` で除外しており，ローカルにのみ置く．
