# MedMNIST to Neural Network Console Converter

このツールは、MedMNISTデータセットをソニーのNeural Network Console（NNC）で使用できる形式に変換します。

## セットアップ

必要なパッケージは既にインストール済みです：
- medmnist
- pillow
- numpy
- pandas
- tqdm

## 使い方

### 1. 利用可能なデータセットを確認

```bash
python prepare_for_nnc.py --list
```

利用可能なデータセット：
- **pathmnist**: 病理組織画像（9クラス、107,180サンプル）
- **chestmnist**: 胸部X線画像（14疾患、112,120サンプル）
- **dermamnist**: 皮膚病変画像（7クラス、10,015サンプル）
- **pneumoniamnist**: 肺炎X線画像（2クラス、5,856サンプル）
- **breastmnist**: 乳房超音波画像（2クラス、780サンプル）
- **bloodmnist**: 血液細胞画像（8クラス、17,092サンプル）
- その他多数...

### 2. データセットを変換

```bash
# 肺炎データセットを変換する例
python prepare_for_nnc.py --dataset pneumoniamnist --output ./pneumoniamnist_nnc

# 皮膚病変データセットを変換する例
python prepare_for_nnc.py --dataset dermamnist --output ./dermamnist_nnc

# 病理画像データセットを変換する例
python prepare_for_nnc.py --dataset pathmnist --output ./pathmnist_nnc
```

### 3. 出力ファイル

変換が完了すると、以下のファイルが生成されます：

```
output_directory/
├── README.txt              # データセット情報
├── train.csv              # 訓練データ（画像パスとラベル）
├── val.csv                # 検証データ（画像パスとラベル）
├── test.csv               # テストデータ（画像パスとラベル）
├── train/                 # 訓練画像（PNG形式）
│   ├── 000000.png
│   ├── 000001.png
│   └── ...
├── val/                   # 検証画像（PNG形式）
│   └── ...
└── test/                  # テスト画像（PNG形式）
    └── ...
```

### 4. Neural Network Consoleで使用

1. **Neural Network Consoleを開く**

2. **新しいプロジェクトを作成**

3. **DATASETタブを開く**

4. **訓練データをインポート**
   - `train.csv`を選択してインポート
   - 列の設定を確認：
     - `x:image` → 画像ファイルのパス
     - `y:label` → ラベル（0, 1, 2...）

5. **検証データをインポート（オプション）**
   - `val.csv`を選択してインポート

6. **EDITタブでニューラルネットワークを設計**
   - 入力層：画像サイズに合わせて設定（例：28x28x1 または 28x28x3）
   - 畳み込み層、プーリング層などを追加
   - 出力層：クラス数に合わせて設定

7. **TRAININGタブで学習を実行**
   - エポック数、バッチサイズなどを設定
   - 学習を開始

## サンプル：PneumoniaMNIST

既に変換済みのPneumoniaMNISTデータセットが `./pneumoniamnist_nnc/` にあります：

- **タスク**: 肺炎の二値分類（正常 vs 肺炎）
- **画像サイズ**: 28×28 (グレースケール)
- **訓練データ**: 4,708サンプル
- **検証データ**: 524サンプル
- **テストデータ**: 624サンプル
- **クラス**: 0=正常、1=肺炎

### 推奨ネットワーク構成例

```
Input (28x28x1)
    ↓
Convolution (16フィルタ, 3x3)
    ↓
ReLU
    ↓
MaxPooling (2x2)
    ↓
Convolution (32フィルタ, 3x3)
    ↓
ReLU
    ↓
MaxPooling (2x2)
    ↓
Affine (128ユニット)
    ↓
ReLU
    ↓
Affine (2ユニット) ← 2クラス分類
    ↓
Softmax
```

## よくある質問

### Q: データセットのダウンロードに失敗した場合は？

A: 大きいデータセットの場合、ネットワークの問題でダウンロードが失敗することがあります。その場合：
1. より小さいデータセット（pneumoniamnist、breastmnistなど）を試す
2. 再度実行する（キャッシュされたデータを使用）

### Q: カスタム画像サイズは使用できますか？

A: 現在のスクリプトは、MedMNISTのデフォルトサイズ（28×28）を使用しています。カスタムサイズが必要な場合は、スクリプトを編集してください。

### Q: カラー画像とグレースケール画像の違いは？

A:
- グレースケール: pneumoniamnist (1チャンネル)
- カラー: pathmnist, dermamnist, breastmnist (3チャンネル)

Neural Network Consoleで入力層の設定を適切に調整してください。

## 参考リンク

- [MedMNIST公式サイト](https://medmnist.com/)
- [Neural Network Console](https://dl.sony.com/)
- [MedMNIST論文](https://arxiv.org/abs/2010.14925)

## ライセンス

MedMNISTデータセットは、各データセットの元のライセンスに従います。詳細は[MedMNIST公式サイト](https://medmnist.com/)をご確認ください。
