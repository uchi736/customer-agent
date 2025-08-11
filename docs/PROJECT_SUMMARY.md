# XYZ Helpdesk Agent - プロジェクトサマリー

## プロジェクト構成

### 実装完了状態
- **バージョン**: v1.6
- **LLMプロバイダー**: Vertex AI (Google Cloud)
- **チャットモデル**: Gemini 2.5 Flash
- **埋め込みモデル**: text-embedding-004 (768次元)
- **代替埋め込み**: Azure text-embedding-ada-002 (1536次元) - 準備済み

### ディレクトリ構造
```
customer-agent/
├── main.py                    # CLIメインアプリケーション
├── requirements.txt           # 依存パッケージ
├── .env                       # 環境変数設定
├── CLAUDE.md                  # プロジェクト仕様書
├── README.md                  # セットアップガイド
├── TECHNICAL_DOCUMENTATION.md # 技術詳細文書
├── test_report.md             # テスト結果レポート
├── db/                        # データベーススキーマ
├── data/                      # サンプルデータ
├── src/                       # ソースコード
│   ├── core/                  # コア機能
│   ├── llm/                   # LLM統合
│   ├── rag/                   # RAG検索エンジン
│   ├── ingestion/             # データ取り込み
│   └── utils/                 # ユーティリティ
└── tests/                     # ユニットテスト
```

## 主要機能

### 1. RAG（Retrieval Augmented Generation）
- **ハイブリッド検索**: FTS（全文検索）+ ベクトル検索 + RRF統合
- **Top-K**: 3件（固定）
- **RRF_K**: 60（固定）

### 2. LLM統合
- **Vertex AI Gemini 2.5 Flash**: 回答生成・プラン生成
- **Vertex AI text-embedding-004**: 埋め込み生成（768次元）
- **Azure OpenAI** (オプション): text-embedding-ada-002（1536次元）

### 3. リフレクション機能
- 確信度0.8未満で自動改善
- 最大3回の再試行
- 温度0.1で安定評価

### 4. データベース
- PostgreSQL 15+ 
- pgvector拡張（オプション）
- FTSフォールバック対応

## CLIコマンド

```bash
# 質問応答
python main.py ask -q "質問内容"

# 対話モード
python main.py interactive

# データ取り込み
python main.py ingest --type manual file.pdf
python main.py ingest-dir --type qa data/qa/

# 管理
python main.py init-db    # DB初期化
python main.py stats       # 統計表示
python main.py config      # 設定確認
```

## 環境変数（.env）

```env
# LLMプロバイダー
LLM_PROVIDER=vertexai
VERTEX_PROJECT_ID=gen-lang-client-0613431636
VERTEX_LOCATION=asia-northeast1

# モデル
CHAT_MODEL=gemini-2.5-flash
EMBED_MODEL=text-embedding-004

# Azure埋め込み（オプション）
USE_AZURE_EMBEDDINGS=false  # trueで有効化
AZURE_EMBED_DEPLOYMENT=text-embedding
AZURE_EMBED_MODEL=text-embedding-ada-002

# データベース
PG_URL=postgresql://user:pass@host:5432/db
PG_SCHEMA=rag_helpdesk

# RAGパラメータ
TOP_K=3
RRF_K=60
ENABLE_REFLECTION=true
```

## パフォーマンス

| 指標 | 目標 | 実測 | 状態 |
|------|------|------|------|
| 単純質問応答 | ≤30秒 | 4-10秒 | ✅ |
| 複雑質問応答 | ≤120秒 | 20-60秒 | ✅ |
| 埋め込み生成 | - | 0.3-0.5秒 | ✅ |
| FTS検索 | - | 0.1-0.2秒 | ✅ |

## Azure Embeddings有効化手順

1. Azure OpenAI Studioで`text-embedding`デプロイメントを作成
2. `.env`ファイルを編集:
   ```env
   USE_AZURE_EMBEDDINGS=true
   ```
3. アプリケーション再起動

## トラブルシューティング

| 問題 | 解決策 |
|------|--------|
| 文字化け（Windows） | UTF-8エンコーディング設定 |
| pgvectorエラー | `CREATE EXTENSION vector;` 実行 |
| Vertex AI認証エラー | `gcloud auth application-default login` |
| Azureデプロイメントエラー | Azure OpenAI Studioで作成 |

## 今後の拡張計画

1. **キャッシュ機能**: 頻出質問の高速化
2. **フィードバック機能**: ユーザー評価の収集
3. **マルチ言語対応**: 英語・中国語サポート
4. **Web UI**: ブラウザベースインターフェース

## 連絡先

技術的な質問や問題報告は、プロジェクトのGitHubリポジトリまたは開発チームまでご連絡ください。

---
最終更新: 2025-08-10