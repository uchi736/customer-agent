# プロジェクト構成（整理後）

## ディレクトリ構造

```
customer-agent/
├── 📄 main.py                  # CLIメインアプリケーション（従来版）
├── 📄 main_langgraph.py        # LangGraph版メインアプリケーション
├── 📄 requirements.txt         # 依存パッケージ
├── 📄 README.md               # プロジェクト概要
├── 📄 CLAUDE.md               # Claude Code用仕様書
├── 📄 .env                    # 環境設定（Git除外）
├── 📄 .env.example            # 環境設定テンプレート
│
├── 📁 src/                    # ソースコード
│   ├── agents/               # LangGraphエージェント
│   │   ├── nodes.py         # RAGノード実装
│   │   └── rag_graph.py     # グラフ構造定義
│   │
│   ├── core/                 # コア機能
│   │   ├── config.py        # 設定管理
│   │   ├── database.py      # DB接続
│   │   └── constants.py     # 定数定義
│   │
│   ├── llm/                  # LLM統合
│   │   ├── embeddings.py    # 埋め込み生成
│   │   ├── azure_embeddings.py      # Azure埋め込み
│   │   ├── answer_generator.py      # 回答生成基底
│   │   └── unified_generator.py     # 統合生成器
│   │
│   ├── ingestion/            # データ取り込み
│   │   ├── document_loader.py   # 文書読み込み
│   │   └── ingestor.py         # 取り込み処理
│   │
│   ├── rag/                  # RAG機能
│   │   └── search_engine.py # 検索エンジン
│   │
│   ├── state/                # 状態管理
│   │   └── rag_state.py     # RAG状態定義
│   │
│   └── utils/                # ユーティリティ
│       ├── text_processor.py    # テキスト処理
│       └── error_handler.py     # エラー処理
│
├── 📁 data/                   # データファイル
│   ├── manuals/              # マニュアル文書
│   │   └── sample_manual.json
│   └── qa/                   # QAデータ
│       └── sample_qa.csv
│
├── 📁 db/                     # データベース
│   ├── schema.sql            # スキーマ定義
│   └── drop_schema.sql       # スキーマ削除
│
├── 📁 docs/                   # ドキュメント
│   ├── START_HERE.md         # クイックスタート
│   ├── PLANNING_AND_REFLECTION_LOGIC.md  # 詳細仕様
│   ├── PERFORMANCE_OPTIMIZATION.md       # 性能最適化
│   ├── LESSONS_LEARNED.md               # 学習事項
│   └── ...その他ドキュメント
│
├── 📁 scripts/                # スクリプト
│   ├── disable_reflection.bat    # リフレクション無効化
│   └── switch_to_azure.bat      # Azure切り替え
│
├── 📁 tests/                  # ユニットテスト
│   ├── test_config.py
│   ├── test_database.py
│   └── test_text_processor.py
│
└── 📁 temp_tests/            # 一時テストファイル
    ├── test_comprehensive.py
    ├── test_langgraph.py
    └── quick_test.py

```

## 主要ファイル説明

### メインアプリケーション
- **main_langgraph.py**: 本番用LangGraph版（推奨）
- **main.py**: 従来版（互換性のため保持）

### 設定ファイル
- **.env**: 実際の環境設定（APIキー等）
- **.env.example**: テンプレート（新規設定時に使用）

### コア機能（src/）
- **agents/**: LangGraphのノードとグラフ定義
- **core/**: 設定・DB接続などの基盤機能
- **llm/**: 各種LLMプロバイダー統合
- **ingestion/**: データ取り込み処理
- **rag/**: 検索・回答生成のRAG機能

### データ（data/）
- **manuals/**: システムマニュアル（JSON形式）
- **qa/**: よくある質問と回答（CSV形式）

### ドキュメント（docs/）
- **START_HERE.md**: 初めに読むべきガイド
- **PLANNING_AND_REFLECTION_LOGIC.md**: 内部ロジック詳細
- **PERFORMANCE_OPTIMIZATION.md**: パフォーマンス調整

## 使用方法

### 1. 初期設定
```bash
# 仮想環境作成
python -m venv .venv
.venv\Scripts\activate

# 依存パッケージインストール
pip install -r requirements.txt

# 環境設定
cp .env.example .env
# .envを編集してAPIキーを設定
```

### 2. データベース準備
```bash
# PostgreSQL起動
pg_ctl start

# スキーマ作成
python main.py init-db

# データ投入
python main.py ingest --type manual data/manuals/sample_manual.json
python main.py ingest --type qa data/qa/sample_qa.csv
```

### 3. 実行
```bash
# 対話モード（推奨）
python main_langgraph.py interactive

# 単発質問
python main_langgraph.py ask "質問内容"
```

## 開発ガイド

### 新機能追加
1. `src/agents/nodes.py`にノード追加
2. `src/agents/rag_graph.py`でグラフ更新
3. `src/state/rag_state.py`で状態拡張

### テスト実行
```bash
# ユニットテスト
pytest tests/

# 統合テスト
python temp_tests/test_comprehensive.py
```

### デバッグ
```bash
# デバッグモード起動
python main_langgraph.py --debug interactive

# ログレベル変更
export LOG_LEVEL=DEBUG
```

## トラブルシューティング

### よくある問題
1. **DB接続エラー**: PostgreSQLが起動しているか確認
2. **API認証エラー**: .envのAPIキーを確認
3. **遅いレスポンス**: `ENABLE_REFLECTION=false`で高速化

詳細は`docs/`内の各ドキュメントを参照してください。