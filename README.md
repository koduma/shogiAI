<img width="1917" height="1028" alt="shogiAI" src="https://github.com/user-attachments/assets/f321328e-3441-4f3b-b055-62244f09fa99" />


# ShogiAI

C++17 で実装された USI プロトコル対応の将棋エンジンおよび勝率定跡システムです。評価関数部には [やねうらおのFANBOX「つようら王11mini/microを無料公開」](https://yaneurao.fanbox.cc/posts/12761272)（[公式サイト解説記事](https://yaneuraou.yaneu.com/2026/10/14/tsuyou-11-mini-micro-released-under-mit-license/)）で MIT License 公開された **つようら王11mini**（`SFNN_ka2_4096_8_64_progress8`: `nn.bin` + `progress.bin`）アーキテクチャを採用し、[やねうら王 (YaneuraOu)](https://github.com/yaneurao/YaneuraOu) 準拠の Lazy SMP 並列探索部および **水匠5・やねうら王へそのままexe差し替え可能な勝率定跡生成・運用システム**を備えています。

## 主な機能・特徴

| 領域 | 実装内容 |
|---|---|
| **盤面・合法手生成部（完全ビットボード）** | [やねうら王](https://github.com/yaneurao/YaneuraOu) 流の 128-bit `Bitboard`（SSE2/SSE4.1/BMI1/BMI2 PEXT対応）、L1/L2常駐型飛角香スライダー利きテーブル（内側63マス集約 `mid63`）、王手駒 `checkers_` 差分管理、遅延ピン・空き王手ブロッカー一括計算（`slider_blockers`）、`do_move` 不要の合法手・王手回避生成、O(1)二歩マスク、4サイクル王手判定、X-ray対応ビットボード `see_ge`、ターゲットマスク型高速1手詰め `find_mate_1ply` |
| **評価関数 (`nn.bin` + `progress.bin`)** | [YaneuraOu `evaluate_nnue.cpp`](https://github.com/yaneurao/YaneuraOu/blob/master/source/eval/nnue/evaluate_nnue.cpp) 互換の `SFNNWithoutPsqt` (`Features=K-A2(Friend)[1791->4096x2],Network=SFNN-4096{LayerStack=8}`, `COMPRESSED_LEB128` 展開対応, 最適 `FV_SCALE=24`)、`progress.bin`（`81×1548` 倍精度KPロジスティック回帰・Q16固定小数点）による8段階 LayerStack 選択、玉プレーン事前畳み込み＋Plyインデックス型アキュムレータスタックによる全合法手1〜2要素差分更新、`fc0` 32Bインターリーブ＋4倍アンロール AVX2 / SSE2 SIMD ベクトル化、スレッド独立 `EvalHash` キャッシュ |
| **並列探索・`nodelimit`** | SplitMix64 XOR ロックフリー 4-way クラスタ置換表、Lazy SMP マルチスレッド並列探索（`Threads`）、全スレッド合算ノード数を厳密制限するアトミック `nodelimit`、段階的 `MovePicker`、SEE、1手詰め判定、Singular Extension、IIR・RFP・NMP・LMP・LMR |
| **勝率定跡作成部 (`winrate_book_gen`)** | **多様性付き貪欲法（Diverse Greedy Self-Play）＋各局面50局ロールアウト方式**。まず最善手からの評価値低下を許容幅（`--diversity-cp`）以内に抑えつつ未訪問分岐ボーナス＋Softmaxで指し手の多様性を確保した自己対局を1局行い、得られた応手1列を初期盤面から1手ずつ順番にすべて **自己対局50局**（`--games 50`）で実測して `(Zobristハッシュ値, 先手勝率)` を `winrate_book.db` に書き込む |
| **勝率定跡運用部 (`winrate_book_player`)** | ShogiGUI に1つ登録するだけで動作する USI プロキシエンジン。現盤面の Zobrist ハッシュ値を計算し、`winrate_book.db` に定跡手があれば記録されている先手勝率に対する **minimax探索**（先手は先手勝率最大化・後手は先手勝率最小化）を行って即時着手し、定跡になければ別の将棋エンジン（`ChildEnginePath`: `shogi_engine.exe` や水匠5・やねうら王）へ透過的に指し継がせる |
| **文字化けゼロ（純ASCIIコンソール/USI出力）・水匠5自動適応** | ShogiGUI や Windows コマンドプロンプト（CP932）で文字化けが起きないよう全実行時ログ・USI `info string` を 100% 純 ASCII 英語に統一。水匠5等の内蔵定跡抑止、`NetworkDelay=0`、`nodelimit` ⇔ `NodesLimit` 自動変換、`nodelimit` 指定時のスレッド過剰分割防止（`AutoScaleThreadsOnNodeLimit`）に対応 |

## Windows (MinGW-w64) ビルド方法（別PC持ち運び対応 `-static`）

```bat
REM 1. 通常の将棋AI本体 (shogi_engine.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\main.cpp src\board.cpp src\movegen.cpp src\eval.cpp src\search.cpp -Isrc -static -lpthread -o shogi_engine.exe

REM 2. 勝率定跡作成部 (winrate_book_gen.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\book_gen_main.cpp src\board.cpp src\movegen.cpp src\usi_proc.cpp src\winrate_book.cpp -Isrc -static -lpthread -o winrate_book_gen.exe

REM 3. 勝率定跡運用部・ShogiGUI登録用プロキシエンジン (winrate_book_player.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\book_player_main.cpp src\board.cpp src\movegen.cpp src\usi_proc.cpp src\winrate_book.cpp -Isrc -static -lpthread -o winrate_book_player.exe
```

### CMake ビルド（Linux / macOS / Windows）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/shogi_tests
```

## 評価関数ファイル（`nn.bin` / `progress.bin`）の配置

リポジトリ同梱の `src/eval/nn.bin` および `src/eval/progress.bin` は **0バイト（空）のダミーファイル** です。
* **付属の `shogi_engine.exe` を使う場合**: [やねうらおのFANBOX](https://yaneurao.fanbox.cc/posts/12761272) のつようら王11mini `nn.bin` と `progress.bin` を実行ファイル横の `eval/` フォルダに配置してください。
* **水匠5 / やねうら王の `.exe` に差し替える場合**: そのエンジンの `.exe` と `eval/nn.bin` をそのまま利用できます。

## 勝率定跡DB（`winrate_book.db`）のゼロからの作成と ShogiGUI での運用

### 1. ゼロからの勝率定跡DB作成（多様性付き貪欲法1局 -> 1手ずつ自己対局50局）

```bat
REM 例: 大域自己対局1局=128万ノード (--global-nodes 1280000)、局所自己対局50局=2.5万ノード (--local-nodes 25000) でゼロから新規作成
winrate_book_gen.exe --reset --engine shogi_engine.exe --book winrate_book.db --global-lines 20 --max-ply 50 --global-nodes 1280000 --local-games 50 --local-nodes 25000 --diversity-cp 35 --workers 4

REM 既存 winrate_book.db にさらに新しい多様性ラインを追加したい場合（--reset を外して実行）
winrate_book_gen.exe --engine shogi_engine.exe --book winrate_book.db --lines 30 --max-ply 50 --games 50

REM 別フォルダの水匠5 / やねうら王を直接指定する場合（MultiPV を自動認識して高速に多様性候補を評価します）
winrate_book_gen.exe --reset --engine "C:\engines\Suisho5\YaneuraOu-by-gcc.exe" --book winrate_book.db --lines 30 --games 50

REM 現在の winrate_book.db の先手minimax最善PVと後手対主要初手カバー率を確認
winrate_book_gen.exe --stats --book winrate_book.db
```

### 2. ShogiGUI でのエンジン設定方法

* ShogiGUI の **「ツール」→「エンジン設定」→「追加」では `winrate_book_player.exe` を登録**します。
* 主な USI オプション：
  * `BookFile`: `winrate_book.db` のパス
  * `BookMinimaxDepth`: 定跡勝率 minimax 探索の最大深さ（既定 `32`）
  * `BookRandomMarginCp`: 定跡手選択時のランダム幅 cp（既定 `0` ＝ 純粋な勝率 minimax 最善手）
  * `ChildEnginePath`: 定跡外で指し継ぐ将棋エンジン `.exe`（既定 `shogi_engine.exe`、水匠5や別エンジンのパス指定可）
  * `Threads` / `USI_Hash` / `nodelimit` (`NodesLimit`): 子エンジンへ自動転送されます。

## License

MIT License
