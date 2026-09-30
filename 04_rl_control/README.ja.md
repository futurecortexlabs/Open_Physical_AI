# #04 指示位置対応のPPOロボット制御

[English](README.md) | **日本語**

赤いキューブを「右20cm」などの指示どおりの位置へ運ぶ、Isaac Sim 上の強化学習の実験です。
**1つの PPO 方策**（観測から次の行動を決めるニューラルネットワーク）が、指示された目標に合わせて
接近から退避までの全工程をこなします。目標ごとに別のモデルを用意する必要はありません
（このような方策を goal-conditioned 方策と呼びます）。

指定できる目標は、次の2通りです。

- **日本語の指示**：「右20cm」「左10cm」「奥15cm」「右15cm 奥10cm」など。
  方向（右・左・奥・手前）は録画カメラから見た向きで、距離はキューブの初期位置から 5〜30cm です。
- **ロボット座標系の XY 座標**（メートル）：x = 0.35〜1.10、y = -0.40〜0.40

## 結果

| モデル | 評価条件 | 全工程成功＋2秒維持 |
|---|---|---:|
| `models/ppo_multigoal_final.pt`（最新） | 全方向5〜30cm、16種類の指示、開始姿勢のばらつき最大 | **224/1,024（21.88%）** |
| `models/ppo_near_best.pt`（以前） | 近距離の固定位置のみ | **250/256（97.66%）** |

最新モデルは目標の 90% に届いていません。近距離の 97.66% は条件の狭い別モデルの値なので、
最新モデルの成功率として扱わないでください。詳しくは[最終学習レポート](docs/training_report.md)と
[結果一覧](results/README.ja.md)を参照してください。

## PPO が学習すること

PPO の行動は「手先の XYZ 移動量」と「グリッパーの開閉指令」の4次元です。観測には関節の状態、手先の位置、
キューブの位置、目標までの差、直前の行動などが含まれます。工程ごとにプログラムを切り替えることはせず、
全工程を同じ方策が担当します。

PPO 以外の部分（人が作ったもの）として、次のものが残っています。

- 手先の XYZ 移動量を関節の目標角度へ変換する IK
- 手先を下向きに保つ姿勢制御
- 関節の可動域制限と重力補償
- 報酬・成功条件・カリキュラム（易しい課題から徐々に難しくする学習計画）の設計

手本となる動作データ（教師データ）、行動クローニング（BC）、DAgger、人による途中操作は使っていません。

## 準備

1. Isaac Sim 6.0.1 と、CUDA 対応 PyTorch が使える Python 環境を用意します。
2. [共通USDの説明](../assets/README.ja.md)に従い、`assets/crx20ia_l+Robotiq_2F_85_edit+rsd455.usd` を配置します。
3. リポジトリのルートを作業ディレクトリにします。

公開モデルは、配置した USD の SHA-256 ハッシュが学習時の値
`b84294802d13626d46c43ab8519eb620c47241a4f5b5601a704e28d7fa0cf7b9` と一致する場合だけ実行できます。
ロボット構成が異なる場合は、その環境で学習し直す必要があります。

以下では、Isaac Sim と PyTorch を使える Python の実行ファイルを `$PpoPython` とします。
パスは各自の環境に合わせてください（例は Isaac Lab の仮想環境）。

```powershell
$PpoPython = 'C:\IsaacLab\env_isaaclab\Scripts\python.exe'
```

## 指示して動かす

```powershell
& $PpoPython .\04_rl_control\run_ppo_command.py `
  --checkpoint .\04_rl_control\models\ppo_multigoal_final.pt `
  --instruction '右20cm' `
  --record .\04_rl_control\results\my_right20cm.mp4
```

2方向を組み合わせた指示や、XY 座標も指定できます。

```powershell
& $PpoPython .\04_rl_control\run_ppo_command.py --checkpoint .\04_rl_control\models\ppo_multigoal_final.pt --instruction '左15cm 手前10cm'
& $PpoPython .\04_rl_control\run_ppo_command.py --checkpoint .\04_rl_control\models\ppo_multigoal_final.pt --goal-xy 0.70 0.05
```

終了コードは、全工程を成功して2秒維持できたら `0`、課題に失敗したら `1`、実行エラーなら `2` です。
指示で変わるのは方策に渡す目標だけで、モデルの重みや成功条件は変わりません。

## 16種類の指示で評価する

```powershell
& $PpoPython .\04_rl_control\validate_ppo.py `
  --checkpoint .\04_rl_control\models\ppo_multigoal_final.pt `
  --eval-task full --min-success-rate 0.9 `
  --seeds 8001 8002 8003 8004 --num-envs 256 `
  --verify-steps 60 --output-dir .\04_rl_control\runs\public_validation
```

16種類の指示をそれぞれ64回、合計1,024回試行します。合格とするには、全体・seed ごと・指示ごとの
成功率がすべて 90% 以上である必要があります。seed は乱数の種で、学習に使っていない値を指定することで、
初めて見る条件での実力を測ります。

## 追加で学習する

```powershell
& $PpoPython .\04_rl_control\train_ppo_until_target.py `
  --checkpoint .\04_rl_control\models\ppo_multigoal_final.pt `
  --output-dir .\04_rl_control\runs\continuation `
  --rounds 12 --train-seconds 1800 --num-envs 256 `
  --target-rate 0.9 --first-eval-seed 8101 --confirm-candidate
```

30分の学習と評価を1区間として最大12区間くり返し、目標の成功率に達したら止まります（`--confirm-candidate` を付けると、別の seed でもう一度合格を確かめます）。途中で止めたいときは、出力先に `STOP` という名前のファイルを置くと区切りのよいところで終了します。
RTX 5070 Ti 環境で直近に実行したときは、学習6時間と区間ごとの評価をあわせて約7時間29分かかりました。
最大区間数まで回って終了しても、90% に達したとは限りません。出力先の `runs/` は生成物なので Git には含めません。

PPO は試行の経験を増やしながら報酬の高い行動を学ぶため、適切な条件で学習を重ねれば成功率の向上が期待できます。
ただし成功率が単調に上がる保証はなく、長時間学習すれば必ず 90% に届くわけでもありません。
区間ごとの独立評価を見て、停滞や性能低下があれば、カリキュラムやハイパーパラメータを見直します。

## 主なファイル

| ファイル | 役割 |
|---|---|
| `ppo_pick_place.py` | 学習・評価のエントリーポイント |
| `run_ppo_command.py` | 日本語の指示または XY 座標を与えて1回実行 |
| `train_ppo_until_target.py` | 時間制限付きの追加学習と独立評価 |
| `validate_ppo.py` | 複数 seed での合格判定 |
| `summarize_ppo_stages.py` | 工程別・指示別の集計 |
| `compare_ppo_evaluations.py` | 同じ条件で行った評価どうしの比較 |
| `ppo/` | PPO、環境、IK、目標、記録処理 |
| `tests/` | シミュレータ不要の単体テスト |

技術的な詳細は `docs/` にあります（日本語）：[設計](docs/ppo_multigoal.md)、[最終学習レポート](docs/training_report.md)、[検証記録](docs/validation.md)。

## テスト

```powershell
python -m unittest discover -s .\04_rl_control\tests -v
```

## 制約

- 全方向5〜30cm での成功率は 21.88% で、実用段階ではありません。
- 30cm の指示は、最終評価でほとんど成功していません。
- 「つかめたか」の判定の一部は、接触力ではなく位置と指の関節角度から推定しています。
- シミュレーションでの成功は、実機での安全性や再現性を保証しません。
- PyTorch のチェックポイントは、信頼できる配布元のものだけを読み込んでください。

[前へ：#03](../03_multi_picking/README.ja.md) ｜ [シリーズ一覧へ戻る](../README.ja.md)
