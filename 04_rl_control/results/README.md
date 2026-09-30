# 公開結果

公開版では、最終結果と比較に必要な代表データだけを残しています。

note用トップ画像：[note_cover_1280x670.jpg](note_cover_1280x670.jpg)（成功動画の4.7秒地点から抽出）

## 指示位置対応モデル

- [工程別・指示別評価](multigoal_final_stages.md)
- [機械可読JSON](multigoal_final_stages.json)
- モデル：`../models/ppo_multigoal_final.pt`
- SHA-256：`9d5646780f2865b0e535c9b410d07b477cb4c09b856271e74a8cb6e21e171049`
- 評価：seed 7245〜7248、16指示、合計1,024試行
- 全工程と完了後2秒維持：**224/1,024（21.88%）**

このモデルの成功動画はまだ保存していません。

## 最も成功率が高かったPPO動画

[近距離ピック＆プレース動画](near_best.mp4)

- モデル：`../models/ppo_near_best.pt`
- 固定近距離条件：**250/256（97.66%）**
- [近距離の工程別評価](near_best_stages.md) / [JSON](near_best_stages.json)
- [最大開始難易度での比較](near_best_full_stages.md) / [JSON](near_best_full_stages.json)
- 録画対象は結果確認前に固定したseed 909・env 0
- 配置後も同じPPOを60ステップ動かし、2秒維持まで成功

97.66%は固定近距離条件だけの値です。同じモデルは最大開始難易度で0/256であり、全方向5〜30cmにも対応しません。

## 成功条件

全工程成功には、持ち上げ履歴、目標誤差3.5cm未満、低速、開放、9cm以上の退避を10ステップ連続で要求します。最終成功は、さらに同じPPO方策で60ステップ以上条件を維持した試行です。
