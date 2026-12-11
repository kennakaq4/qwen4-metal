<img src="assets/icon.svg" width="64" height="64" alt="">

# qwen4-metal — Zero-Dependency Native Apple Silicon Metal Engine for Qwen4-35B-A3B

> **English Summary**: `qwen4-metal` (`build/q4engine`) is a zero-dependency, single-binary C++20 / Objective-C++ / Metal inference engine purpose-built for **Qwen4-35B-A3B** (`qwen4_moe` / `qwen4_exp`), inspired by [oMLX](https://github.com/jundot/omlx). It compiles in ~5 seconds using only macOS `/usr/bin/clang++` (`make -j4`) with all Metal shaders embedded in the executable, directly loads MLX 2/3/4/6/8-bit `.safetensors`, and serves OpenAI & Anthropic (**Claude Code**) APIs.  
> - **16 GB Mac (`Apple M1 Pro 16GB`, real `Qwen4-35B-A3B-oQ2.5e-mtp` 25.9 GiB)**: **`19.85–20.40 tok/s` decode, `0.86 s` warm TTFT (`36.1 tok/s` prefill), `0 swaps`, `4.02 GiB` peak dirty footprint** via Unified-Memory Zero-Copy GPU Expert Slot LRU + `F_NOCACHE` 8-thread NVMe Active-Expert Streaming.  
> - **32–48 GB Mac (RAM-resident 40-layer kernel benchmark on M1 Pro 16-core GPU)**: **`32.94 tok/s` (`T=1`) / `41.23 tok/s` (Lightning MTP) decode, `290.3 tok/s` (`T=128`) prefill**.

**会社PCのように Homebrew / Python / 外部ライブラリを自由にインストールできない環境でも、macOS 標準の `clang++` と Metal だけでビルドして動かせる**、[oMLX](https://github.com/jundot/omlx) 着想の **Qwen4-35B-A3B (`qwen4_moe` / `qwen4_exp`) 専用ネイティブ推論エンジン** です。

外部ランタイム・外部依存ライブラリ **ゼロ**。Metal シェーダも実行ファイル内に埋め込んだ **単一バイナリ (`build/q4engine`)** として動作します。

---

## 主な特徴（oMLX からの取り込み + 専用最適化）

- **依存ゼロ・単一ネイティブバイナリ (C++20 / Objective-C++ / Metal)**
  - 必要なのは macOS の `/usr/bin/clang++` と標準フレームワーク (`Metal`, `Foundation`, `Accelerate`) のみ。
  - 全40層 + Final Mixer + LM Head を **1本の並列 Metal コマンドバッファ (`MTLDispatchTypeConcurrent`)** で連続実行し、独立したプロジェクション群や Routed/Shared MoE を GPU 上で同時実行。
- **Qwen4-35B-A3B アーキテクチャをネイティブ実装**
  - **Hyper-Connections (`hc_count=4, hc_lowrank=256`)**、**Gated DeltaNet (GDN × 30層)**、**Qwen Sparse Attention (QSA × 10層 + GPU Radix Top-K ブロック選択 + Split-KV FlashDecoding + 出力ゲート)**、**256-Expert MoE (Top-8 + Shared Expert)**、**Per-Layer N-gram Embedding (PLE)** を専用 Metal カーネルで実装。
  - `T=1` 向け `packed_uint4` / 4行先行ロード GEMV・融合 HC (`hc_write_and_rmsnorm` / `hc_down_inj` / `hc_up_mix` により 200+ バリア＆ディスパッチ削減)・GDN `in_proj_zba` 縦結合＆融合 `gdn_conv1d_silu_split_l2norm`＆`float4`/`ushort4` コアレス `gdn_recurrence`・共有エキスパート融合 SwiGLU (`T=1..8`)・64-TG 2段並列 `argmax`、`T>=2` 向け 3 段階 MoE インダイレクト分岐（`tb==1` ゼロ SRAM / `tb in 2..4` 4KB FP32 SRAM / `T>=9, tb>=5` +8パディング 5.75KB ハードウェア MMA）、`T>=16` 向け **Chunked 並列 GDN (WY 変換 + FP32 `simdgroup_float8x8` MMA)**、`T>=9` 向け **`BK=64` +8バンク競合回避 13.5KB SRAM MMA32×64（2/3/4/8-bit 全対応、既定 `--prefill-chunk 128`、中間 `lm_head` 省略）**、長文 QSA 向け **BF16 `ik_pooled_cache` + `packed_char4`/`ushort4` ベクトル化 + Split-KV FlashDecoding** を搭載。
  - `O(1)` ゼロアロケーション `MTLComputePipelineState` MRU キャッシュ、`SequenceState` 常駐プール再利用（リクエスト間の GPU バッファ再確保ゼロ）、HTTP クライアント切断（Claude Code の `Esc` キャンセル等）のプリフィルチャンク・デコード各ステップ即時検知中断を搭載。
- **Lightning MTP 投機的デコード（最優先機能）**
  - `mtp.layers.0` (1層 QSA+MoE + `fc_embedding` / `fc_hidden`) でドラフトを生成し、メイン40層で一括検証 (`T = depth + 1`)。Greedy 時は全ドラフトステップを **1 本の Metal コマンドバッファ** で連続実行し、長文プロンプトや Prefix Cache ヒット時も末尾最大 1024 トークンで MTP を自動プライミング。
  - Greedy 一致および Leviathan 棄却サンプリングに対応し、棄却時は **GDN (conv + 単一 pre-verify SSM からの 30層並列 GPU リプレイ復元で -412 MB 省メモリ) / PLE (history + dilated conv) / QSA (KV + indexer) / MTP キャッシュ** をすべて厳密にロールバック。
- **8-bit QSA KV キャッシュ量子化 (`--kv-q8`) & 任意 GDN BF16 状態 (`--gdn-bf16`)**
  - QSA 10層 + MTP 1層の K/V キャッシュを対称 per-token per-head `int8` + FP32 スケールで格納（`ik_raw` インデクサは BF16 維持）。KV メモリ・帯域を **約 50% 削減**（64K コンテキストで `1.38 GiB → 0.70 GiB`、128K で `2.76 GiB → 1.40 GiB`）。
  - オプションの `--gdn-bf16` で 30層 GDN `ssm_state` を BF16 格納＋FP32 演算でき、GDN 状態メモリ・Prefix Cache サイズも半減可能（既定は FP32 維持）。
- **PLE N-gram & Active-Expert MoE のハイブリッド SSD ストリーミング（16 GB〜48 GB Mac 対応）**
  - **PLE オフロード (`--ple-ssd`)**: 10.5〜12.8 GB に達する PLE N-gram テーブルを `madvise(MADV_DONTNEED)` + `F_NOCACHE` 並列 `pread()` でオンデマンド読み出し（量子化生バイト LRU キャッシュ）。48 GB Mac では本体常駐 ~20–22 GB で高速動作。
  - **16 GB Mac 向け Zero-Copy GPU Expert Pool & Active-Expert MoE ストリーミング (`--moe-ssd`, `--moe-ssd-layers`, `--moe-cache-mb`, `--ram-budget-gb`)**: サブシャード 16KB ページ境界ゼロコピー `MTLBuffer` 切り出し（オフロード対象テンソルの Metal `IOGPU` ワイヤリング完全ゼロ化）＋ **Unified Memory `MTLBuffer` 直置き Expert スロット LRU プール（キャッシュヒット時の `memcpy` 完全 0 バイト）** ＋ `F_NOCACHE` 並列 NVMe `pread()` と Shared Expert GPU 実行の非同期オーバーラップにより、各トークンで発火する `8/256 (3.125%)` のエキスパートのみを処理。**16 GB Apple M1 Pro 実機上で `Qwen4-35B-A3B-oQ2.5e-mtp` をスワップゼロ (`0 swaps`)・最大 `20.40 tok/s`・ウォーム TTFT `0.86 s` で実行可能**。
- **2階層 RAM L1 + 非同期 SSD L2 Hybrid Prefix Cache (`--ram-cache-mb`, `--cache-dir`, `--cache-max-gb`)**
  - **RAM L1 キャッシュ**: サーバー起動時・対話 REPL 時に自動有効化（48 GB Mac で既定 **2048 MB**、16 GB Mac で 512 MB）。生成完了後の最新状態や非 Thinking 時の `<think>` 直前境界も SSD I/O ゼロで保持し、Q8/BF16 ネイティブ形式の `memcpy` 即時復元で Claude Code のマルチターン／ツールループを `<1 ms` で再開。
  - **非同期 SSD L2 キャッシュ**: バックグラウンド書込スレッドで TTFT をブロックせずに適応ストライド（`≤256t: 64` / `≤4096t: 512` / `>4096t: 1024`）の `.q4state` v2 を原子保存し、LRU 容量上限 (`--cache-max-gb`) で自動削除。
  - Anthropic 互換 `usage.cache_read_input_tokens` および OpenAI 互換 `usage.prompt_tokens_details.cached_tokens` としてキャッシュヒット数を返却。
- **MLX 量子化 safetensors 直接ロード（両レイアウト自動判定）**
  - `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` / `-oQ3e-mtp` / `-oQ2.5e-mtp` / `-4bit` / `-6bit` / `-8bit`（`language_model.model.*`, zero-centered RMSNorm, `shards.0..127`, 2/3/4/6/8-bit 混在）
  - `mlx-community/Qwen4-35B-A3B-4bit-text` 等の `mlx-lm` 系（`model.*`, ones-centered RMSNorm, stacked `block_inject_weight`, per-head `ngram_embedding.0..15`）
- **実用的なローカル API サーバー (`serve`) & サンプリング**
  - OpenAI 互換 (`/v1/chat/completions`, `/v1/models`)・Anthropic / **Claude Code** 互換 (`/v1/messages`, `/v1/messages/count_tokens`, `Transfer-Encoding: chunked`)・SSE ストリーミング・`/health` を POSIX ソケットのみで実装。
  - **マルチバイト UTF-8 ストリーミングバッファリング**により日本語・絵文字のトークン境界分割による文字化け／不正 JSON を防止。
  - **Thinking モード**（OpenAI `chat_template_kwargs.enable_thinking` / `enable_thinking` → `reasoning_content`、Anthropic `thinking.type == "enabled" | "adaptive"` → `thinking` / `thinking_delta` + `signature_delta`）および **Tool Calling**（`tools` の Qwen ChatML 注入と `<tool_call>` → OpenAI `tool_calls` / Anthropic `tool_use` 変換）に対応。
  - **CORS (`OPTIONS` プリフライト + `Access-Control-Allow-Origin: *`)** およびスレッド並行接続処理により、推論中でも `/health`・`/v1/models` がブロックされず即応答。
  - `temperature` / `top_k` / `top_p` (`top_k=0` 含む) / `min_p` / `repetition_penalty` / `presence_penalty` / `frequency_penalty` / `seed` に対応。

---

## ビルド方法

```bash
git clone https://github.com/kennakaq4/qwen4-metal.git
cd qwen4-metal
make -j4
```

生成物: `build/q4engine`（単一バイナリ、他ファイルへの実行時依存なし）

---

## 使い方

### 1. 単発推論 / 対話モード (`run`)

```bash
# 単発プロンプト実行（Lightning MTP + PLE SSD オフロード + Prefix Cache）
./build/q4engine run \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --prompt "Apple Silicon で Metal カーネルを高速化するコツを3点教えて" \
  --mtp --mtp-depth 3 \
  --ple-ssd --ple-cache-mb 256 \
  --cache-dir ~/.cache/q4engine --cache-max-gb 16.0 \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.05 \
  --repetition-penalty 1.05 --presence-penalty 0.0 --frequency-penalty 0.0 \
  --max-tokens 512

# --prompt を省略すると対話 REPL モードで起動
./build/q4engine run --model /path/to/Qwen4-35B-A3B-oQ4e-mtp --mtp --ple-ssd
```

### 2. ローカル API サーバー (`serve`)

```bash
./build/q4engine serve \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --host 127.0.0.1 --port 8080 \
  --mtp --mtp-depth 3 \
  --ple-ssd --ple-cache-mb 256 \
  --cache-dir ~/.cache/q4engine --cache-max-gb 16.0
```

主な CLI フラグ（`run` / `serve`）:
- `--ram-cache-mb <MB>`: RAM L1 Prefix Cache 上限（`serve` / 対話 REPL では自動設定: 48 GB Mac 既定 `2048` MB / 16 GB Mac `512` MB、`0` で無効）
- `--cache-dir <dir>` / `--cache-max-gb <GB>`: SSD L2 Prefix Cache の保存先と LRU 容量上限（既定 `16.0` GB、`0` で無制限）
- `--kv-q8` / `--kv-f32`: QSA KV キャッシュ精度（既定 BF16、`--kv-q8` で 8-bit 量子化し KV RAM・帯域を約半減）
- `--gdn-bf16`: GDN 30層の `ssm_state` を BF16 格納（FP32 演算）にし、GDN 状態 RAM・Prefix Cache 容量を半減（任意・既定 FP32）
- `--max-seq <N>` / `--prefill-chunk <N>`: 最大コンテキスト長（既定 `32768`）とプリフィルチャンクサイズ（既定 `128`）
- `--ple-ssd` / `--ple-ram` / `--ple-cache-mb <MB>`: PLE N-gram テーブルの SSD オフロードとホットキャッシュ容量
- `--moe-ssd` / `--moe-ram` / `--moe-ssd-layers <N>` / `--moe-cache-mb <MB>`: Routed MoE エキスパートの `F_NOCACHE` SSD ストリーミング層数と生バイト Expert LRU キャッシュ容量（16 GB Mac では自動有効化）
- `--ram-budget-gb <GB>` / `--cmd-layers <N>`: モデル常駐 RAM バジェット上限と Metal コマンドバッファ分割層数
- `--temp`, `--top-p`, `--top-k`, `--min-p`, `--repetition-penalty`, `--presence-penalty`, `--frequency-penalty`, `--seed`: サンプリング制御
- `--thinking`: Thinking モードを既定で有効化（API リクエスト単位で上書き可能）

OpenAI 互換エンドポイント確認例:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "こんにちは"}],
    "max_tokens": 128,
    "stream": true
  }'
```

Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`) にも対応しています。

### 2.5 Claude Code のバックエンドモデルとして使う（48 GB Mac 推奨プリセット）

Claude Code は `ANTHROPIC_BASE_URL` でローカルサーバーへ向けられます。Claude Code のシステムプロンプト＋ツール定義は長大（1〜2万トークン級）になるため、**RAM L1（`--ram-cache-mb 2048`）＋ SSD L2（`--cache-dir`）＋ `--kv-q8`** の併用を推奨します。

```bash
# 1. q4engine サーバーを起動（メモリ 48 GB Mac / 64K コンテキスト推奨設定）
./build/q4engine serve \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --host 127.0.0.1 --port 8080 \
  --mtp --mtp-depth 3 \
  --ple-ssd --ple-cache-mb 512 \
  --max-seq 65536 --kv-q8 --prefill-chunk 128 \
  --ram-cache-mb 2048 \
  --cache-dir ~/.cache/q4engine --cache-max-gb 16.0

# 2. 別ターミナルで Claude Code を q4engine に向けて起動
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_AUTH_TOKEN=q4engine \
ANTHROPIC_API_KEY="" \
ANTHROPIC_MODEL=qwen4-35b-a3b \
ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b \
ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b \
ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
claude
```

**48 GB ユニファイドメモリ Mac でのメモリ使用量目安 (`Qwen4-35B-A3B-oQ4e-mtp`)**:

| コンポーネント | 64K コンテキスト (`--max-seq 65536 --kv-q8`) | 128K コンテキスト (`--max-seq 131072 --kv-q8`) | 備考 |
|---|---:|---:|---|
| モデル本体重み (`oQ4e-mtp`, PLE SSD) | ~20–22 GB | ~20–22 GB | PLE 10.5 GB は SSD オフロード |
| PLE ホットキャッシュ (`--ple-cache-mb 512`) | 0.5 GB | 0.5 GB | 1024 MB まで増量可 |
| RAM L1 Prefix Cache (`--ram-cache-mb 2048`) | ≤ 2.0 GB | ≤ 2.0 GB | 複数ターン・ツールループ即ヒット |
| QSA KV + Indexer (`--kv-q8`, 10+1 層) | **0.96 GB** | **1.92 GB** | BF16 比で KV 部を約 50% 削減 |
| GDN 状態 + MTP pre-verify + スクラッチ | ~0.4 GB | ~0.4 GB | GPU リプレイ方式で従来比 -412 MB |
| **合計常駐メモリ** | **~24–26 GB** | **~25–27 GB** | macOS / Claude Code / IDE 用に **20 GB 以上** の余裕 |

毎回環境変数を渡したくない場合は、`~/.claude/settings.json` の `"env"` に設定しておくこともできます:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080",
    "ANTHROPIC_AUTH_TOKEN": "q4engine",
    "ANTHROPIC_API_KEY": "",
    "ANTHROPIC_MODEL": "qwen4-35b-a3b",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen4-35b-a3b",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen4-35b-a3b",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen4-35b-a3b",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"
  }
}
```

### 2.6 16 GB Mac で Qwen4-35B-A3B を動かす推奨プリセット (`Qwen4-35B-A3B-oQ2.5e-mtp`)

メモリ 16 GB の Apple Silicon Mac でも、`Qwen4-35B-A3B-oQ2.5e-mtp`（ディスク容量 25.9 GiB）を **スワップゼロ (`0 swaps`)・約 `20 tok/s`** で実用実行できます。`--no-mtp` 指定時は未使用の MTP 重み (`0.51 GB`) も自動アンロードして常駐 MoE 層に割り当てられるため、**`--no-mtp --kv-q8 --gdn-bf16 --moe-ssd-layers 18`** が 16 GB 機の最速構成です:

```bash
./build/q4engine serve \
  --model /path/to/Qwen4-35B-A3B-oQ2.5e-mtp \
  --host 127.0.0.1 --port 8080 \
  --no-mtp --kv-q8 --gdn-bf16 \
  --moe-ssd-layers 18 --moe-cache-mb 1024 \
  --ple-ssd --ple-cache-mb 128 \
  --max-seq 8192 --ram-cache-mb 256
```

### 3. Metal カーネルベンチマーク (`bench`)

実モデル重みがなくても、40層 Qwen4-35B-A3B（4bit/8bit 混在, 256 experts top-8, 248,320 vocab）と同一形状の合成重みで GPU 性能を計測できます。

```bash
./build/q4engine bench --layers 40 --steps 8 --mtp-depth 3
```

### 4. 自動テスト (`make test`)

```bash
make test
```

テストスイート (`tests/test_contract.py`) は以下を自動検証します:
1. oMLX 公式 Qwen4 コントラクトフィクスチャ（存在する場合: 32 テンソル、`--ple-ssd` / `--ple-ram` 両方で `max_err ~ 2.6e-5`）
2. `oQ4e-mtp` 形式 vs `mlx-lm` 形式（zero/ones-centered norm、stacked `block_inject_weight`、per-head PLE）の完全一致 (`0.0`)
3. MLX アフィン量子化（3/4/6/8-bit + BF16 スケール混在、`T=1/4/32`）の数値一致（`T=1, 4`: `~1e-6`、`T=32` FP16 MMA: `~2e-3`）
4. Lightning MTP 投機的デコードの `--mtp` vs `--no-mtp` トークン完全一致（全棄却・部分採択・全採択の 3 パターン）
5. SSD Hybrid Prefix Cache の復元ヒット（完全一致 + 64トークンブロック一致）と出力完全一致
6. ネイティブ BPE トークナイザ + HTTP/1.1 SSE サーバー（全 6 エンドポイント）
7. マルチバイト UTF-8 ストリーミングバッファリング（分割された日本語・絵文字の正確な復元 + 終端フラッシュ）
8. Thinking モード (`<think>...</think>`) & Tool Calling (`<tool_call>...</tool_call>`) の OpenAI / Anthropic 非ストリーム & SSE 両対応
9. CORS プリフライト (`OPTIONS` 204 + `Access-Control-Allow-Origin: *`) & 推論実行中の `/health`・`/v1/models` 非ブロッキング応答
10. サンプリング制御（`top_k=0` 時の `top_p`、`min_p`、`repetition_penalty`、`presence_penalty`、`frequency_penalty` + MTP 一致）
11. `config.json` トップレベル `root["mtp"]` パース（`num_hidden_layers`, `num_experts`, `num_experts_per_tok`, `rope_theta`）
12. SSD Prefix Cache の LRU 容量上限 (`--cache-max-gb`) とヒット時 `mtime` 更新による eviction
13. `T>=2` MoE エキスパートグルーピングの FP32 数値一致（4bit/8bit、`T=4`・`T=8` vs `T=1` で `< 1e-4`）
14. Claude Code / Anthropic 互換（`POST /v1/messages/count_tokens`、`Transfer-Encoding: chunked`、`thinking: adaptive` + `signature_delta`、`message_start.usage`、モデル名エコーバック、Anthropic エラー形式）
15. 2階層 RAM L1 マルチターン Prefix Cache（MTP 有効時のターン継続ヒット・非 Thinking `<think>` 境界ヒット・非キャッシュ出力完全一致）＋適応ストライド SSD チェックポイント
16. 8-bit QSA KV キャッシュ量子化（`--kv-q8`、Dense+Sparse 両経路の FP32 対比精度 `max_err ~ 3.8e-3`、MTP ＆ Prefix Cache Q8 往復完全一致）
17. 融合 8-bit HC (`K<=256`)・Chunked 並列 GDN (`Dk=128` WY+FP32 MMA、`T=20/32` vs `T=1` `7.75e-7`)・QSA `head_dim=256` ベクトル化 Split-KV FlashDecoding (`2.09e-7`) の厳密一致
18. 単一コマンドバッファ Greedy MTP ドラフト＋Prefix Cache ヒット時のサフィックス MTP プライミング完全一致
19. `--gdn-bf16` 精度 (`1.58e-3`)・MTP ロールバック一致・非同期 `.q4state` v2 ネイティブ Q8/BF16 圧縮保存 (`0.54×` サイズ)
20. 2-bit / 3-bit / `oQ2.5e` 混在量子化 (`T=1` SIMD, `T=4..8` SRAM-Grouped, `T=24` ハードウェア MMA) の FP32 リファレンス数値一致 (`fp32_err ~ 3.5e-6`, `mma_err ~ 3.4e-3`)
21. Zero-Copy GPU Expert Pool + `F_NOCACHE` Active-Expert SSD ストリーミング (`--moe-ssd`, `--moe-ssd-layers`, `--cmd-layers`, `T=1/4/16`, MTP rollback) の `--moe-ram` 対比ビット完全一致 (`0.0`)
22. `SequenceState` 常駐プール再利用 (`allocs=1`) ＋ プリフィルチャンク途中中断 (`should_abort`) ＆ ライブ HTTP 切断時の即時停止・次リクエスト正常復帰

---

## ベンチマーク結果（Apple M1 Pro / 16GB 実測）

### 1. 合成 40層 Qwen4-35B-A3B Metal カーネル性能（RAM 常駐）

| 項目 | 初期版 | 最終最適化後 (Apple M1 Pro, 16-core GPU) | 改善率 / 備考 |
|---|---:|---:|---|
| Prefill (`T=32`, last+head) | 293.1 ms (109.2 tok/s) | **157.7–157.8 ms (202.8–203.0 tok/s)** | **+85.9%** (`BK=64` +8パディング MMA + Chunked GDN + 融合カーネル) |
| Prefill (`T=64`, mid chunk) | ~586 ms (~109 tok/s) | **252.5–253.0 ms (252.9–253.4 tok/s)** | **+132.1% (2.32×)** (+ 中間 `lm_head` 省略 + 13.5KB MMA32×64) |
| Prefill (`T=128`, mid chunk) | ~1172 ms (~109 tok/s) | **441.0–441.2 ms (290.1–290.3 tok/s)** | **+165.8% (2.66×)** (既定 `--prefill-chunk 128` スイートスポット) |
| Decode (`T=1`, MTP off) | 39.5 ms (25.3 tok/s) | **30.36–30.46 ms (32.83–32.94 tok/s)** | **+30.2%** (HC+RMSNorm融合・GDN `zba`/conv融合・`float4` SSM) |
| Verify (`T=4`, MTP on) | 109.3 ms (2.77× T=1) | **76.64 / 78.05 ms (2.52× T=1)** | **-29.9%** (Shared SwiGLU `small_t` 融合 + 64-TG 並列 `argmax`) |
| MTP Head (1 draft, batched) | 4.41 ms | **3.01–3.02 ms** | **-31.7%** (単一コマンドバッファ + 3段 RMSNorm 全融合) |
| 推定実効 MTP (`depth=3`, 70%採択) | ~25.0 tok/s (0.99×) | **35.82–35.93 tok/s (1.09×)** | **+43.7%** (70%採択でも明確に高速化) |
| 推定実効 MTP (`depth=3`, 85%採択) | 29.0 tok/s (1.14×) | **41.22–41.23 tok/s (1.26×)** | **+42.2%** (M2/M3/M4 Pro・Max では Verify/T=1 比がさらに改善) |
| GDN Verify スナップショット RAM | 480 MB | **68 MB** (`--gdn-bf16` 時 **38 MB**) | **-85.8% (-412 MB)** |
| QSA KV + Indexer (64K, `--kv-q8`) | 1.38 GiB (BF16) | **~0.68 GiB (Q8 + BF16 pooled)** | **-50.7%** (`ik_pooled_cache` BF16化 + Split-KV FlashDecoding) |

### 2. 実モデル `Qwen4-35B-A3B-oQ2.5e-mtp` (25.9 GiB) — 16 GB Apple M1 Pro 実機計測

| 構成 (`--moe-cache-mb 1024 --ple-cache-mb 128`) | 常駐重み RAM | ウォーム TTFT | Decode 実測速度 | Expert キャッシュヒット率 | Peak Dirty Footprint / Swaps |
|---|---:|---:|---:|---:|---:|
| **`--moe-ssd-layers 18 --no-mtp --kv-q8 --gdn-bf16` (16GB 最速推奨)** | **8.22 GB** | **0.86–0.88 s (`36.1 tok/s`)** | **18.10–20.40 tok/s** | **81.8% (ウォーム 83.8%)** | **4.02 GiB / `0 swaps`** |
| `--moe-ssd-layers 20 --no-mtp --kv-q8 --gdn-bf16` | 8.20 GB | **0.91–0.96 s (`32.4 tok/s`)** | **16.40–19.36 tok/s** | 80.4% (ウォーム 82.9%) | **4.01 GiB / `0 swaps`** |
| `--moe-ssd-layers 20 --mtp-depth 1` (`採択 55–78%`) | 8.20 GB | 5.30 s | 10.81–11.82 tok/s | 76.9% | 4.67 GiB / `0 swaps` |
| `--moe-ssd-layers 20 --mtp-depth 3` (`採択 ~40%`) | 8.20 GB | 1.20 s (`25.9 tok/s`) | 10.55–10.62 tok/s | 60.3% (ウォーム 76.4%) | 4.62 GiB / `0 swaps` |

---

## ディレクトリ構成

| ファイル | 役割 |
|---|---|
| `Makefile` | 単一コマンドビルド（`src/kernels.metal` を自動埋め込み） |
| `src/json.hpp` | 依存ゼロ JSON パーサ・シリアライザ |
| `src/config.hpp` / `src/config.cpp` | `config.json` パーサ（`qwen4_moe` / `qwen4_exp`・混在量子化・MTP 設定） |
| `src/safetensors.hpp` / `src/safetensors.cpp` | `mmap` ゼロコピーローダ・キー正規化・RMSNorm 自動判定 |
| `src/tokenizer.hpp` / `src/tokenizer.cpp` | HuggingFace `tokenizer.json` バイトレベル BPE + Qwen ChatML |
| `src/ple_ssd.hpp` / `src/ple_ssd.cpp` | PLE N-gram ハッシュ・SSD `pread()` オフロード + FP32 LRU キャッシュ |
| `src/prefix_cache.hpp` / `src/prefix_cache.cpp` | ハイブリッド状態 `.q4state` の SSD 永続化・最長一致復元 |
| `src/metal_runtime.hpp` / `src/metal_runtime.mm` | Metal ランタイム・単一コマンドバッファバッチ・ゼロコピー `MTLBuffer` |
| `src/kernels.metal` | Qwen4 全カスタム Metal カーネル（GEMV/MMA/MoE/HC/GDN/QSA/PLE/MTP） |
| `src/model.hpp` / `src/model.mm` | 40層本体 + 1層 Lightning MTP 実行・ゼロアロケーション状態ロールバック |
| `src/engine.hpp` / `src/engine.cpp` | チャンクプリフィル・Prefix Cache 連携・Lightning MTP 投機的デコードループ |
| `src/server.hpp` / `src/server.cpp` | OpenAI / Anthropic 互換 HTTP/1.1 + SSE サーバー |
| `src/main.cpp` | CLI エントリポイント (`run` / `serve` / `bench` / `verify-fixture`) |
| `tests/test_contract.py` | 契約・量子化・MTP・Prefix Cache・HTTP 統合テストスイート（全22項目） |
| `LICENSE` | MIT License |

---

## Acknowledgments & License

- Architecture, hybrid prefix caching, and Qwen4 contract reference inspired by [oMLX (`jundot/omlx`)](https://github.com/jundot/omlx) and Apple's [MLX](https://github.com/ml-explore/mlx) quantization format.
- Released under the [MIT License](LICENSE).
