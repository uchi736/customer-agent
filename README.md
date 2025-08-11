# XYZ System Helpdesk Agent

pgvectorベースのRAGシステムによる自動応答エージェント（データベースルーティング機能付き）

## 概要

本システムは、PostgreSQL + pgvectorを使用したハイブリッド検索（FTS + ベクトル検索）により、マニュアルと過去QAから適切な回答を自動生成します。質問内容に応じて最適なデータベースを自動選択するインテリジェントルーティング機能を搭載。

### 主な特徴

- **インテリジェントデータベースルーティング**: 質問内容を分析し、マニュアル/QA/両方から最適な検索先を自動決定
- **ハイブリッド検索**: 全文検索（FTS）とベクトル検索を重み付きRRF統合
- **日本語対応**: Janomeによる形態素解析
- **リフレクション機能**: 回答品質の自動評価と改善（最大3回）
- **柔軟なデータ取り込み**: PDF、HTML、CSV、JSONに対応
- **LangGraph統合**: グラフベースの処理フローとステート管理
- **LangSmithトレーシング**: 実行の可視化とデバッグ
- **マルチプロバイダー対応**: Azure OpenAI/OpenAI/Vertex AI (Gemini)

## データベースルーティング戦略

システムは質問を分析し、最適な検索戦略を自動選択します：

| ルート | FTS重み | Vector重み | 用途 |
|--------|---------|------------|------|
| `qa_first` | 0.3 | 0.7 | エラー、ログイン問題、トラブル対応 |
| `qa_only` | 0.0 | 1.0 | 明確なエラーシナリオ |
| `manual_first` | 0.7 | 0.3 | 手順説明、仕様確認、ガイド |
| `manual_only` | 1.0 | 0.0 | 技術仕様、APIドキュメント |
| `parallel` | 0.5 | 0.5 | 一般的な質問、曖昧なクエリ |

## システム要件

- Python 3.12以上
- PostgreSQL 15以上 + pgvector拡張 (0.7.0以上)
- LLMプロバイダー（Azure OpenAI/OpenAI/Vertex AI）のアクセス

## セットアップ

### 1. 仮想環境の作成

```bash
# 仮想環境作成
python -m venv .venv

# 仮想環境の有効化
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
```

### 2. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

### 3. PostgreSQLのセットアップ

```bash
# データベース作成
createdb rag_helpdesk

# pgvector拡張のインストール
psql -d rag_helpdesk -c "CREATE EXTENSION vector;"

# スキーマの適用
psql -d rag_helpdesk -f db/schema.sql
```

### 4. 環境変数の設定

```bash
# .env.exampleをコピーして編集
cp .env.example .env
```

#### 必須設定項目

##### Vertex AI使用時（推奨）
```env
LLM_PROVIDER=vertexai
VERTEX_PROJECT_ID=your-project-id
VERTEX_LOCATION=asia-northeast1
GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account.json
CHAT_MODEL=gemini-2.0-flash-exp
EMBED_MODEL=text-embedding-004
```

##### Azure OpenAI使用時
```env
LLM_PROVIDER=azure
AZURE_OPENAI_API_KEY=your-azure-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-01
CHAT_MODEL=gpt-4o-mini  # デプロイメント名
EMBED_MODEL=text-embedding-3-small  # デプロイメント名
```

##### OpenAI API使用時
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your-openai-api-key
CHAT_MODEL=gpt-4o-mini
EMBED_MODEL=text-embedding-ada-002
```

##### データベース設定
```env
PG_URL=postgresql://username:password@localhost:5432/rag_helpdesk
PG_SCHEMA=rag_helpdesk
```

##### RAGパラメータ（固定推奨）
```env
TOP_K=3
RRF_K=60
ENABLE_REFLECTION=true
ENABLE_CACHE=true
```

### 5. データベース初期化とサンプルデータ

```bash
# データベース初期化
python main_langgraph.py init-db

# サンプルデータの取り込み
python main_langgraph.py ingest --type manual data/manuals/sample_manual.json
python main_langgraph.py ingest --type qa data/qa/sample_qa.csv
```

## 使い方

### 質問応答（LangGraph版 - 推奨）

#### 単発の質問（ルーティング付き）
```bash
# QA優先の例
python main_langgraph.py ask -q "パスワードを忘れました"
python main_langgraph.py ask -q "ログインできません。エラーコード403"

# マニュアル優先の例  
python main_langgraph.py ask -q "インストール手順を教えてください"
python main_langgraph.py ask -q "APIの仕様書はありますか"
```

#### ストリーミングモード（処理状況表示）
```bash
python main_langgraph.py ask -q "システムエラーの対処法" --stream
```

#### メモリ付きセッション（会話継続）
```bash
python main_langgraph.py ask -q "パスワードリセット方法" --memory --session-id session1
python main_langgraph.py ask -q "もう少し詳しく" --memory --session-id session1
```

#### インタラクティブモード
```bash
python main_langgraph.py interactive
```

### データの取り込み

```bash
# マニュアル（PDF/HTML/JSON）
python main_langgraph.py ingest --type manual docs/manual.pdf

# QAデータ（CSV/JSON）
python main_langgraph.py ingest --type qa data/qa.csv

# ディレクトリ一括
python main_langgraph.py ingest-dir --type manual data/manuals/
```

### その他のコマンド

```bash
# システム統計
python main_langgraph.py stats

# 設定確認
python main_langgraph.py config

# グラフ構造の確認
python main_langgraph.py graph-info
```

## プロジェクト構造

```
customer-agent/
├── main_langgraph.py          # LangGraph CLIアプリケーション
├── src/
│   ├── agents/
│   │   ├── nodes.py          # RAGノード（ルーティング機能付き）
│   │   └── rag_graph.py      # LangGraphオーケストレーション
│   ├── prompts/
│   │   └── helpdesk_prompts.py # XYZシステムプロンプト＆ルーティング
│   ├── state/
│   │   └── rag_state.py      # 状態管理（ルーティングフィールド含む）
│   ├── core/
│   │   ├── config.py         # 設定管理
│   │   └── database.py       # データベース操作
│   ├── llm/
│   │   ├── unified_generator.py  # マルチプロバイダーLLM
│   │   └── unified_embeddings.py # マルチプロバイダー埋め込み
│   ├── rag/
│   │   └── search_engine.py  # ハイブリッド検索実装
│   └── utils/
│       └── text_processor.py # 日本語テキスト処理
├── data/
│   ├── manuals/              # マニュアルドキュメント
│   └── qa/                   # QAペア
├── tests/
│   ├── test_database_routing.py # ルーティングテスト
│   └── test_rag_graph_integration.py # 統合テスト
└── db/
    └── schema.sql            # PostgreSQLスキーマ（pgvector）
```

## アーキテクチャ

```
質問入力
  └→ データベースルーター（質問分析・戦略決定）
     └→ プランナー（検索計画立案）
        ├→ FTS検索（manual_docs）※ルーティングに応じてスキップ
        ├→ ベクトル検索（qa_pairs）※ルーティングに応じてスキップ
        └→ 重み付きRRF統合
           └→ LLM回答生成
              └→ リフレクション（品質改善・最大3回）
                 └→ 最終回答（引用付き）
```

## データフォーマット

### QA CSV形式
```csv
question,answer,category,tags
パスワードを忘れました,ログイン画面の「パスワードを忘れた方」リンクから...,認証,"パスワード,リセット"
```

### マニュアル JSON形式
```json
[
  {
    "title": "インストールガイド",
    "section": "初期設定",
    "content": "システムのインストール手順...",
    "page": 1,
    "version": "1.0"
  }
]
```

## テスト

```bash
# 全テスト実行
pytest tests/ -v

# ルーティングテスト
pytest tests/test_database_routing.py -v

# 統合テスト
pytest tests/test_rag_graph_integration.py -v
```

## パフォーマンス

- 単純な質問: ≤30秒
- 複雑な質問（リフレクション含む）: ≤120秒
- データベースルーティングにより検索時間を30-50%削減

## トラブルシューティング

### Windows環境での文字化け
```bash
chcp 65001
set PYTHONIOENCODING=utf-8
```

### PostgreSQL接続エラー
```bash
# PostgreSQLが起動していることを確認
pg_ctl status
pg_ctl start -D /path/to/data
```

### LangSmithトレーシング（デバッグ用）
```env
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your-api-key
LANGSMITH_PROJECT=rag-helpdesk
```

### pgvectorが見つからない
```sql
-- PostgreSQLで実行
CREATE EXTENSION IF NOT EXISTS vector;
```

## パフォーマンスチューニング

### インデックスの更新
```sql
-- 統計情報の更新
ANALYZE manual_docs;
ANALYZE qa_pairs;

-- IVFFLAT再構築（大量データ追加後）
REINDEX INDEX idx_qa_pairs_embedding;
```

### 設定の最適化
`.env`で調整可能：
- `TOP_K`: 検索結果数（デフォルト: 3）
- `RRF_K`: RRF定数（デフォルト: 60）
- `ENABLE_REFLECTION`: リフレクション有効化（デフォルト: true）

## 開発情報

- 詳細な技術仕様: [CLAUDE.md](CLAUDE.md)
- ドキュメント一覧: [docs/README.md](docs/README.md)
- グラフアーキテクチャ図: [docs/architecture/GRAPH_ARCHITECTURE.md](docs/architecture/GRAPH_ARCHITECTURE.md)
- 計画とリフレクションロジック: [docs/architecture/PLANNING_AND_REFLECTION_LOGIC.md](docs/architecture/PLANNING_AND_REFLECTION_LOGIC.md)

## ライセンス

Private - Internal Use Only

## サポート

社内システムサポートチームまでお問い合わせください。