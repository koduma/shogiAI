<img width="1914" height="1006" alt="shogiAI" src="https://github.com/user-attachments/assets/79c0b4a9-210a-4884-9998-6b32e41ee8b6" />



# ShogiAI

C++17 で実装された USI プロトコル対応の将棋エンジンおよび評価値定跡システムです。評価関数部には [やねうらおのFANBOX「つようら王11mini/microを無料公開」](https://yaneurao.fanbox.cc/posts/12761272)（[公式サイト解説記事](https://yaneuraou.yaneu.com/2026/10/14/tsuyou-11-mini-micro-released-under-mit-license/)）で MIT License 公開された **つようら王11mini**（`SFNN_ka2_4096_8_64_progress8`: `nn.bin` + `progress.bin`）アーキテクチャを採用し、[やねうら王 (YaneuraOu)](https://github.com/yaneurao/YaneuraOu) 準拠の Lazy SMP 並列探索部および **「持ち時間1分＋超過後1手2秒（フィッシャー加算なし）」ルール特化のコマンド1発・先後両対応99%勝率定跡作成部（`winrate_book_gen --auto-99`）＆温存1分バンク中盤集中投下型・定跡運用部（`winrate_book_player`）**を備えています。

## 主な機能・特徴

| 領域 | 実装内容 |
|---|---|
| **盤面・合法手生成部（完全ビットボード）** | [やねうら王](https://github.com/yaneurao/YaneuraOu) 流の 128-bit `Bitboard`（SSE2/SSE4.1/BMI1/BMI2 PEXT対応）、L1/L2常駐型飛角香スライダー利きテーブル（内側63マス集約 `mid63`）、王手駒 `checkers_` 差分管理、遅延ピン・空き王手ブロッカー一括計算（`slider_blockers`）、`do_move` 不要の合法手・王手回避生成、O(1)二歩マスク、4サイクル王手判定、X-ray対応ビットボード `see_ge`、ターゲットマスク型高速1手詰め `find_mate_1ply` |
| **評価関数 (`nn.bin` + `progress.bin`)** | [YaneuraOu `evaluate_nnue.cpp`](https://github.com/yaneurao/YaneuraOu/blob/master/source/eval/nnue/evaluate_nnue.cpp) 互換の `SFNNWithoutPsqt` (`Features=K-A2(Friend)[1791->4096x2],Network=SFNN-4096{LayerStack=8}`, `COMPRESSED_LEB128` 展開対応, 最適 `FV_SCALE=24`)、`progress.bin`（`81×1548` 倍精度KPロジスティック回帰・Q16固定小数点）による8段階 LayerStack 選択、玉プレーン事前畳み込み＋Plyインデックス型アキュムレータスタックによる全合法手1?2要素差分更新、`fc0` AVX2 / SSE2 SIMD ベクトル化、スレッド独立 `EvalHash` キャッシュ |
| **並列探索・日本式秒読み時間配分** | SplitMix64 XOR ロックフリー 4-way クラスタ置換表、Lazy SMP マルチスレッド並列探索（`Threads`）、厳密 `nodelimit`、および **日本式「持ち時間＋秒読み（フィッシャーなし）」専用時間配分**（秒読みがあるため持ち時間0到達後も時間切れ負けにならない特性を活かし、持ち時間を44手に死蔵せず勝負所の約10?13手へ重点配分） |
| **定跡作成部 (`winrate_book_gen`)** | **「持ち時間1分＋1手2秒（フィッシャーなし）」専用ワンショット連勝定跡ビルダー（`--auto-99` / `--1m2s`）**。外部エンジン（つようら王11mini / やねうら王 / 水匠5）起動時に `PvInterval=0` を自動強制＋`lowerbound`/`upperbound` 厳密処理により短時間TTヒット時の偽 `0 cp` 記録を100%根絶。独立TT相手エンジンとの実戦自己対局で **先手50連勝ロック＋後手50連勝ロック**を実行し、敗北局は離脱箇所から1280万ノード `0-margin` 幹線を掘削、定跡内千日手（`in-book-sennichite`）発生時はループ直前の次善打開手を即時アンロック。さらに既存DBの偽 `0 cp` 葉・本線PV1欠落・循環を一括修復する `--fix-holes` / `--repair-zeros` を搭載 |
| **定跡運用部 (`winrate_book_player`)** | ShogiGUI に無設定で登録するだけで全CPUコア（`Threads` 自動検出）＆ `USI_Hash=512MB` で稼働する USI プロキシエンジン。Tarjan `min_cycle_idx` GHI安全 O(V+E) 線形時間 DAG メモ化＋千日手嫌悪スコア（`BookDrawContemptCp=20`）＋実戦千日手ループ脱出（`BookAvoidSennichite=true`）により1万?100万局面DBでも数ミリ秒で0秒着手して持ち時間1分を完全温存。定跡離脱後は `go movetime` 上書きを使わず本来の `btime + byoyomi` を保持したまま中盤（20手目以降）の温存バンクを活かす非破壊 `BookByoyomiTimeBoost`（EasyMove即指し・FailLow延長を100%維持し、序盤早期離脱時の持ち時間浪費を防止）を搭載 |
| **文字化けゼロ（純ASCIIコンソール/USI出力）** | ShogiGUI や Windows コマンドプロンプト（CP932）で文字化けが起きないよう全実行時ログ・USI `info string` を 100% 純 ASCII 英語に統一 |

## Windows (MinGW-w64) ビルド方法（別PC持ち運び対応 `-static`）

```bat
REM 1. 将棋AI本体 (shogi_engine.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\main.cpp src\board.cpp src\movegen.cpp src\eval.cpp src\search.cpp -Isrc -static -lpthread -o shogi_engine.exe

REM 2. 定跡作成部 (winrate_book_gen.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\book_gen_main.cpp src\board.cpp src\movegen.cpp src\eval.cpp src\search.cpp src\usi_proc.cpp src\winrate_book.cpp -Isrc -static -lpthread -o winrate_book_gen.exe

REM 3. 定跡運用部・ShogiGUI登録用プロキシエンジン (winrate_book_player.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\book_player_main.cpp src\board.cpp src\movegen.cpp src\eval.cpp src\search.cpp src\usi_proc.cpp src\winrate_book.cpp -Isrc -static -lpthread -o winrate_book_player.exe

REM 4. 多様性マージンElo計測ツール (diversity_bench.exe)
g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -mpopcnt -Wall -Wextra src\diversity_bench_main.cpp src\board.cpp src\movegen.cpp src\eval.cpp src\search.cpp src\usi_proc.cpp src\winrate_book.cpp -Isrc -static -lpthread -o diversity_bench.exe
```

## 「持ち時間1分＋1手2秒（フィッシャーなし）」コマンド一発・作成＆運用手順

### 1. 定跡作成部（コマンド一発）

同じフォルダに `winrate_book_gen.exe`・`shogi_engine.exe`（＋`eval/nn.bin`, `eval/progress.bin`）を置いて次の1行を実行するだけです。

```bat
先手番定跡
winrate_book_gen.exe --book winrate_book.db --engine shogi_engine.exe --auto-99 --side sente --opp-strength 2.5 --near-miss-cp 80 --max-streak-evals 0 --target-streak 100000 --max-trials 1000000

後手番定跡
winrate_book_gen.exe --book gote_book.db --engine shogi_engine.exe --auto-99 --side gote --max-streak-evals 0 --target-streak 100000 --max-trials 1000000
```

* 先手・後手の連勝カウンタを独立管理し、片方が50連勝を達成してロックされると自動的に残り片方の弱点補強へ100%集中します（既存の `winrate_book.db` を引き継ぐ場合は `--reset` を外すだけ）。
* 計算時間が爆発しないよう 1280万ノード探索に既定上限（`--max-streak-evals 1500`）がかかっており、途中で `Ctrl+C` を押してもその時点までの全定跡が安全に保存されます。
* すでに作成済みの `winrate_book.db`（旧版で `0 cp` 葉や浅い本線穴・千日手ループが混入したDB）をリセットせずに修復・強化したい場合は、次の1行を実行してください：
  ```bat
  winrate_book_gen.exe --book winrate_book.db --engine shogi_engine.exe --repair-zeros --max-fix-evals 0
  ```
  （全内部ノードの `0 cp` も含めて再評価する場合は `--repair-zeros` を指定します。）

### 2. 定跡運用部（ShogiGUI にそのまま登録するだけ）

* `winrate_book_player.exe` と同じフォルダに `winrate_book.db` と `shogi_engine.exe`（または `ChildEnginePath` で指定した任意の USI エンジン `.exe`）を置き、ShogiGUI に **`winrate_book_player.exe` を登録して「持ち時間1分・秒読み2秒」で対局開始**するだけです。
* 全CPUコア自動設定・512MB置換表・定跡0秒着手による1分バンク完全温存・定跡離脱直後の中盤集中ブースト（`BookByoyomiTimeBoost=true`）・敗勢枝回避（`BookMinStmEvalCp=-600`）がすべて既定値で自動適用されます。

## License

MIT License
