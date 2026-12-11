<img width="1917" height="1028" alt="shogiAI" src="https://github.com/user-attachments/assets/f321328e-3441-4f3b-b055-62244f09fa99" />


# ShogiAI

C++17 で実装された USI プロトコル対応の将棋エンジンおよび評価値定跡システムです。評価関数部には [やねうらおのFANBOX「つようら王11mini/microを無料公開」](https://yaneurao.fanbox.cc/posts/12761272)（[公式サイト解説記事](https://yaneuraou.yaneu.com/2026/10/14/tsuyou-11-mini-micro-released-under-mit-license/)）で MIT License 公開された **つようら王11mini**（`SFNN_ka2_4096_8_64_progress8`: `nn.bin` + `progress.bin`）アーキテクチャを採用し、[やねうら王 (YaneuraOu)](https://github.com/yaneurao/YaneuraOu) 準拠の Lazy SMP 並列探索部および **水匠5・つようら王・やねうら王へそのまま指し継ぎ可能な非対称レパートリー評価値定跡生成・運用・多様性Elo測定システム**を備えています。

## 主な機能・特徴

| 領域 | 実装内容 |
|---|---|
| **盤面・合法手生成部（完全ビットボード）** | [やねうら王](https://github.com/yaneurao/YaneuraOu) 流の 128-bit `Bitboard`（SSE2/SSE4.1/BMI1/BMI2 PEXT対応）、L1/L2常駐型飛角香スライダー利きテーブル（内側63マス集約 `mid63`）、王手駒 `checkers_` 差分管理、遅延ピン・空き王手ブロッカー一括計算（`slider_blockers`）、`do_move` 不要の合法手・王手回避生成、O(1)二歩マスク、4サイクル王手判定、X-ray対応ビットボード `see_ge`、ターゲットマスク型高速1手詰め `find_mate_1ply` |
| **評価関数 (`nn.bin` + `progress.bin`)** | [YaneuraOu `evaluate_nnue.cpp`](https://github.com/yaneurao/YaneuraOu/blob/master/source/eval/nnue/evaluate_nnue.cpp) 互換の `SFNNWithoutPsqt` (`Features=K-A2(Friend)[1791->4096x2],Network=SFNN-4096{LayerStack=8}`, `COMPRESSED_LEB128` 展開対応, 最適 `FV_SCALE=24`)、`progress.bin`（`81×1548` 倍精度KPロジスティック回帰・Q16固定小数点）による8段階 LayerStack 選択、玉プレーン事前畳み込み＋Plyインデックス型アキュムレータスタックによる全合法手1?2要素差分更新、`fc0` AVX2 / SSE2 SIMD ベクトル化、スレッド独立 `EvalHash` キャッシュ |
| **並列探索・`nodelimit`** | SplitMix64 XOR ロックフリー 4-way クラスタ置換表、Lazy SMP マルチスレッド並列探索（`Threads`）、全スレッド合算ノード数を厳密制限するアトミック `nodelimit`、段階的 `MovePicker`、SEE、奇数手詰めソルバ、Singular Extension、Correction History、ProbCut、IIR・RFP・NMP・LMP・LMR |
| **定跡DB作成部 (`winrate_book_gen`)** | **先後非対称レパートリー掘削（自手番マージン `0` 完全最善 × 相手番のみ多様性分岐 ＋ 大域1280万ノード1パス直接記録 ＋ ±600勝勢打ち切り）方式**。既定 `--side both` で奇数ラインは先手レパートリー（先手＝マージン `0` の1280万ノード `MultiPV=1` 完全最善手 `[S]`、後手＝`--diversity-cp` / `--midgame-margin`＋未訪問ボーナスによる多様応手 `[O]`）、偶数ラインは後手レパートリー（後手＝マージン `0` 完全最善手 `[G]`、先手＝多様応手 `[O]`）を交互に掘削。既探索幹線キャッシュにより重複1280万ノード探索を自動スキップし、途中で先手評価値が **`+600` 超で `(hash, 30000)`**・**`-600` 未満で `(hash, -30000)`** を記録して即時次ラインへ移行 |
| **定跡DB運用部 (`winrate_book_player`)** | ShogiGUI に1つ登録するだけで動作する USI プロキシエンジン。**レパートリー分離型 DB内 minimax 探索**（既定深さ `200`手・上限 `512`手）により、自手番では自陣レパートリーとして認可された完全最善手（先手番＝`S`、後手番＝`G`）のみを選択して相手ミス頼みの楽観バイアス（幻の `±30000` 誘導）を完全遮断しつつ、相手番では全登録応手に対する最悪ケースを評価。DB未登録局面または自手番レパートリー終端到達時は別の将棋エンジン（`ChildEnginePath`: つようら王mini・水匠5・やねうら王・`shogi_engine.exe` 等）へ透過的に指し継ぎ |
| **多様性マージンElo計測部 (`diversity_bench`)** | 任意の外部 USI `.exe`（ソースコード不要の **つようら王mini `.exe`**・水匠5・やねうら王・`shogi_engine.exe` 等）を子プロセス起動し、**「元のエンジン（`0/0` 純粋最善手）」vs「多様性指定エンジン（`--diversity-cp X --midgame-margin Y`）」** の先後交互連続対局を自動実行。勝率・Elo差・95%信頼区間（Trinomial-Wilson区間）・優越確率（LOS）・序中盤別の非最善手率と平均評価値損（cp/手）を純ASCII出力（`--sweep` 一括比較対応） |
| **文字化けゼロ（純ASCIIコンソール/USI出力）・外部エンジン自動適応** | ShogiGUI や Windows コマンドプロンプト（CP932）で文字化け・Shift-JIS `0x5C` パス破損が起きないよう全実行時ログ・USI `info string` を 100% 純 ASCII 英語に統一。外部 `.exe` の `MultiPV` / `PvInterval=0`・内蔵定跡自動抑止（`USI_OwnBook=false`）・`nodelimit` ⇔ `NodesLimit` 自動変換・`go ponder` / `ponderhit` 透過制御に対応 |

## Windows (MinGW-w64) ビルド方法（別PC持ち運び対応 `-static`）

```bat
REM 1. 通常の将棋AI本体 (shogi_engine.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\main.cpp src\board.cpp src\movegen.cpp src\eval.cpp src\search.cpp -Isrc -static -lpthread -o shogi_engine.exe

REM 2. 定跡DB作成部・非対称掘削対応 (winrate_book_gen.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\book_gen_main.cpp src\board.cpp src\movegen.cpp src\eval.cpp src\search.cpp src\usi_proc.cpp src\winrate_book.cpp -Isrc -static -lpthread -o winrate_book_gen.exe

REM 3. 定跡DB運用部・ShogiGUI登録用プロキシエンジン (winrate_book_player.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\book_player_main.cpp src\board.cpp src\movegen.cpp src\eval.cpp src\search.cpp src\usi_proc.cpp src\winrate_book.cpp -Isrc -static -lpthread -o winrate_book_player.exe

REM 4. 多様性マージン (x, y) Elo・勝率・95%信頼区間 計測ツール (diversity_bench.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\diversity_bench_main.cpp src\board.cpp src\movegen.cpp src\eval.cpp src\search.cpp src\usi_proc.cpp src\winrate_book.cpp -Isrc -static -lpthread -o diversity_bench.exe
```

### CMake ビルド（Linux / macOS / Windows）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/shogi_tests
```

## 評価関数ファイル（`nn.bin` / `progress.bin`）の配置

リポジトリ同梱の `src/eval/nn.bin` および `src/eval/progress.bin` はダミーファイルです。
* **付属の `shogi_engine.exe` を使う場合**: [やねうらおのFANBOX](https://yaneurao.fanbox.cc/posts/12761272) のつようら王11mini `nn.bin` と `progress.bin` を実行ファイル横の `eval/` フォルダに配置してください。
* **つようら王mini / 水匠5 / やねうら王の `.exe` ファイルを直接使う場合**: ソースコードは不要で、`--engine` や `ChildEnginePath` にその `.exe` パスを指定する（または同じフォルダに置く）だけでそのまま利用できます。

## 定跡DB（`winrate_book.db`）の非対称作成・運用・多様性Elo測定

### 1. 非対称レパートリー定跡DB作成（自手番マージン `0` 完全最善 × 相手番のみ多様性分岐）

旧版の対称掘削で作ったDBから切り替える際は、最初に **`--reset`** を付けて新規作成してください。自手番は常にマージン `0`（1280万ノード `MultiPV=1` の完全最善手）だけが記録され、`--diversity-cp` / `--midgame-margin` は**相手側の応手を広く網羅するためだけ**に使われます。

```bat
REM 奇数ライン=先手用(先手0cp・後手多様)、偶数ライン=後手用(後手0cp・先手多様)で144ライン新規作成
winrate_book_gen.exe --reset --engine "shogi_engine.exe" --book winrate_book.db --lines 144 --max-ply 200 --diversity-cp 35 --midgame-margin 15

REM 既存の winrate_book.db にさらに(先手後手多様)ラインを追記拡張する場合（--reset を外して実行）
winrate_book_gen.exe --engine "shogi_engine,exe" --book winrate_book.db --lines 144 --max-ply 200 --side symmetric --diversity-cp 2 --midgame-margin 2

REM 先手番レパートリーだけを集中して掘り足したい場合 (--side sente) / 後手番だけなら (--side gote)
winrate_book_gen.exe --engine "shogi_engine.exe" --book winrate_book.db --side sente --lines 50 --max-ply 200

REM 現在の winrate_book.db のレパートリー内訳・先手200手minimax最善PV・後手主要初手8戦型カバー率を確認
winrate_book_gen.exe --stats --book winrate_book.db
```

### 2. ShogiGUI での運用方法（レパートリー分離 DB内 minimax ＋ 定跡外は別エンジンへ指し継ぎ）

* ShogiGUI の **「ツール」→「エンジン設定」→「追加」で `winrate_book_player.exe` を登録**します。
* 主な USI オプション：
  * `BookFile`: 定跡DBファイル（既定 `winrate_book.db`）
  * `BookMinimaxDepth`: DBファイル内 minimax 探索の最大深さ（既定 `200`、範囲 `1?512`）
  * `BookRandomMarginCp`: 定跡手選択時のランダム許容幅 cp（既定 `0` ＝ 純粋な評価値 minimax 最善手）
  * `ChildEnginePath`: 現盤面がDBファイルにないとき（または自手番レパートリー終端）に指し継ぐ将棋エンジン `.exe`（`tuyouraou_mini.exe` 等）
  * `Threads` / `USI_Hash` / `nodelimit` (`NodesLimit`): 指し継ぎ先の将棋エンジンへ自動転送されます。

### 3. （参考）多様性マージン `(x, y)` の単体Elo差実測 (`diversity_bench.exe`)

```bat
diversity_bench.exe --engine "shogi_engine.exe" --sweep 35:20,15:5,20:0 --games 40 --nodes 500000
```

## License

MIT License
