<img width="1917" height="1028" alt="shogiAI" src="https://github.com/user-attachments/assets/f321328e-3441-4f3b-b055-62244f09fa99" />


# ShogiAI

C++17 で実装された USI プロトコル対応の将棋エンジンおよび評価値定跡システムです。評価関数部には [やねうらおのFANBOX「つようら王11mini/microを無料公開」](https://yaneurao.fanbox.cc/posts/12761272)（[公式サイト解説記事](https://yaneuraou.yaneu.com/2026/10/14/tsuyou-11-mini-micro-released-under-mit-license/)）で MIT License 公開された **つようら王11mini**（`SFNN_ka2_4096_8_64_progress8`: `nn.bin` + `progress.bin`）アーキテクチャを採用し、[やねうら王 (YaneuraOu)](https://github.com/yaneurao/YaneuraOu) 準拠の Lazy SMP 並列探索部および **水匠5・つようら王・やねうら王へそのまま指し継ぎ可能な評価値定跡生成・運用・多様性Elo測定システム**を備えています。

## 主な機能・特徴

| 領域 | 実装内容 |
|---|---|
| **盤面・合法手生成部（完全ビットボード）** | [やねうら王](https://github.com/yaneurao/YaneuraOu) 流の 128-bit `Bitboard`（SSE2/SSE4.1/BMI1/BMI2 PEXT対応）、L1/L2常駐型飛角香スライダー利きテーブル（内側63マス集約 `mid63`）、王手駒 `checkers_` 差分管理、遅延ピン・空き王手ブロッカー一括計算（`slider_blockers`）、`do_move` 不要の合法手・王手回避生成、O(1)二歩マスク、4サイクル王手判定、X-ray対応ビットボード `see_ge`、ターゲットマスク型高速1手詰め `find_mate_1ply` |
| **評価関数 (`nn.bin` + `progress.bin`)** | [YaneuraOu `evaluate_nnue.cpp`](https://github.com/yaneurao/YaneuraOu/blob/master/source/eval/nnue/evaluate_nnue.cpp) 互換の `SFNNWithoutPsqt` (`Features=K-A2(Friend)[1791->4096x2],Network=SFNN-4096{LayerStack=8}`, `COMPRESSED_LEB128` 展開対応, 最適 `FV_SCALE=24`)、`progress.bin`（`81×1548` 倍精度KPロジスティック回帰・Q16固定小数点）による8段階 LayerStack 選択、玉プレーン事前畳み込み＋Plyインデックス型アキュムレータスタックによる全合法手1〜2要素差分更新、`fc0` AVX2 / SSE2 SIMD ベクトル化、スレッド独立 `EvalHash` キャッシュ |
| **並列探索・`nodelimit`** | SplitMix64 XOR ロックフリー 4-way クラスタ置換表、Lazy SMP マルチスレッド並列探索（`Threads`）、全スレッド合算ノード数を厳密制限するアトミック `nodelimit`、段階的 `MovePicker`、SEE、奇数手詰めソルバ、Singular Extension、Correction History、ProbCut、IIR・RFP・NMP・LMP・LMR |
| **定跡DB作成部 (`winrate_book_gen`)** | **多様性付き貪欲法（大域評価値1280万ノード読み自己対局1回・1パス直接記録＋±600勝勢打ち切り）方式**。大域評価値 **1280万ノード読み**（`--global-nodes 12800000`）の自己対局1局の中で未訪問分岐ボーナス＋Softmaxにより指し手の多様性を確保しながら `(Zobristハッシュ値, 先手視点評価値)` を1手ごとに即時記録し、途中で先手評価値が **`+600` を超えたら `(ハッシュ値, 30000)`**、**`-600` を下回ったら `(ハッシュ値, -30000)`** を記録してその line を即座に終了し次の line へ進む（`--threshold 600` 既定） |
| **定跡DB運用部 (`winrate_book_player`)** | ShogiGUI に1つ登録するだけで動作する USI プロキシエンジン。現盤面の Zobrist ハッシュ値を照合し、`winrate_book.db` に登録されており定跡遷移可能なときは **DBファイル内 minimax 探索**（既定深さ `200`手・上限 `512`手；先手は先手視点評価値最大化・後手は先手視点評価値最小化）を行って即時着手し、現盤面がDBファイルにないとき（または定跡終端葉到達時）は別の将棋エンジン（`ChildEnginePath`: つようら王mini・水匠5・やねうら王・`shogi_engine.exe` 等）へ透過的に指し継がせる |
| **多様性マージンElo計測部 (`diversity_bench`)** | 任意の外部 USI `.exe`（ソースコード不要の **つようら王mini `.exe`**・水匠5・やねうら王・`shogi_engine.exe` 等）を子プロセス起動し、**「元のエンジン（`0/0` 純粋最善手）」vs「多様性指定エンジン（`--diversity-cp X --midgame-margin Y`）」** の先後交互連続対局を自動実行。勝率・Elo差・95%信頼区間（Trinomial-Wilson区間）・優越確率（LOS）・序盤/中盤それぞれの非最善手選択率と平均評価値損（cp/手）を純ASCII出力（複数 `(X, Y)` 組の一括 `--sweep` 比較にも対応） |
| **文字化けゼロ（純ASCIIコンソール/USI出力）・外部エンジン自動適応** | ShogiGUI や Windows コマンドプロンプト（CP932）で文字化け・Shift-JIS `0x5C` パス破損が起きないよう全実行時ログ・USI `info string` を 100% 純 ASCII 英語に統一。外部 `.exe` の `MultiPV` / `PvInterval=0`・内蔵定跡自動抑止（`USI_OwnBook=false`）・`nodelimit` ⇔ `NodesLimit` 自動変換・`go ponder` / `ponderhit` 透過制御に対応 |

## Windows (MinGW-w64) ビルド方法（別PC持ち運び対応 `-static`）

```bat
REM 1. 通常の将棋AI本体 (shogi_engine.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\main.cpp src\board.cpp src\movegen.cpp src\eval.cpp src\search.cpp -Isrc -static -lpthread -o shogi_engine.exe

REM 2. 定跡DB作成部 (winrate_book_gen.exe)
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

## 定跡DB（`winrate_book.db`: `(ハッシュ値, 先手評価値)`）の作成・運用・多様性Elo測定

### 1. つようら王mini `.exe` vs つようら王mini `.exe` (`--diversity-cp X --midgame-margin Y`) のElo差実測

`diversity_bench.exe` は **`.exe` ファイルしか無い外部 USI エンジン（つようら王mini等）** をそのまま複数プロセス起動し、内蔵定跡を自動OFFにしたうえで「元のつようら王mini（純粋最善手 `0/0`）」と「`x, y` 多様性付きのつようら王mini」を同一ノード数・先後交互で連続対局させます。

```bat
REM 単一の (x=15, y=5) 設定で 元のつようら王mini.exe と 100局（1手100万ノード）対戦して Elo差と95%信頼区間を計測
diversity_bench.exe --engine "C:\engines\TsuyouraOu_mini.exe" --diversity-cp 15 --midgame-margin 5 --games 100 --nodes 1000000

REM 複数の (x:y) 候補（例: 35:20, 15:5, 20:0）を一括で連続計測し、最後に比較テーブルを出力
diversity_bench.exe --engine "C:\engines\TsuyouraOu_mini.exe" --sweep 35:20,15:5,20:0 --games 100 --nodes 500000

REM winrate_book_gen 実行時と全く同じ総ノード分割（MultiPV総ノード=N）込みの実効強さを測る場合
diversity_bench.exe --engine "C:\engines\TsuyouraOu_mini.exe" --diversity-cp 15 --midgame-margin 5 --mode bookgen --games 100 --nodes 1000000
```

### 2. 定跡DB作成（多様性付き貪欲法 大域1280万ノード自己対局1回 → 直接 `(ハッシュ値, 先手評価値)` を記録）

```bat
REM 既定で大域評価値 = 1280万ノード (--global-nodes 12800000)、1パスでそのまま (ハッシュ値, 先手評価値) を記録
winrate_book_gen.exe --reset --engine "C:\engines\TsuyouraOu_mini.exe" --book winrate_book.db --lines 144 --max-ply 200 --diversity-cp 15 --midgame-margin 5

REM 既存の winrate_book.db にさらに多様性ラインを追記拡張する場合（--reset を外して実行）
winrate_book_gen.exe --engine "C:\engines\TsuyouraOu_mini.exe" --book winrate_book.db --lines 50 --max-ply 200 --diversity-cp 15 --midgame-margin 5

REM 現在の winrate_book.db の先手minimax最善PV（深さ200手）と後手主要初手カバー率を確認
winrate_book_gen.exe --stats --book winrate_book.db
```

### 3. ShogiGUI での運用方法（DB内 minimax 探索 ＋ 定跡外は別エンジンへ指し継ぎ）

* ShogiGUI の **「ツール」→「エンジン設定」→「追加」で `winrate_book_player.exe` を登録**します。
* 主な USI オプション：
  * `BookFile`: 定跡DBファイル（既定 `winrate_book.db`）
  * `BookMinimaxDepth`: DBファイル内 minimax 探索の最大深さ（既定 `200`、範囲 `1〜512`）
  * `BookRandomMarginCp`: 定跡手選択時のランダム許容幅 cp（既定 `0` ＝ 純粋な評価値 minimax 最善手）
  * `ChildEnginePath`: 現盤面がDBファイルにないときに指し継ぐ別の将棋エンジン `.exe`（既定 `shogi_engine.exe`、つようら王mini・水匠5・やねうら王等のパスを指定可能）
  * `Threads` / `USI_Hash` / `nodelimit` (`NodesLimit`): 指し継ぎ先の将棋エンジンへ自動転送されます。

## License

MIT License
