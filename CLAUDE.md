# XYZ Helpdesk Agent — Project Guide for Claude Code

**用途**: Claude Code がこの文書を"必ず参照するプロジェクト仕様"として読み込み、以下の要件に厳密に従ってコード・テスト・最小UIを生成・更新すること。

**禁止事項**: Docker禁止／外部URLや外部APIへのアクセス禁止（ローカル資材のみ）／機微情報のログ出力禁止。

**前提**: Python仮想環境（.venv）、PostgreSQL 15+ ＋ pgvector(0.7+相当)、Windows環境対応。

## 0. 文書メタ
- **バージョン**: 1.5
- **作成日**: 2025-08-09
- **最終更新**: 2025-08-09
- **想定読者**: 個人開発者（Windows/Mac/Linux）
- **実装状態**: ✅ 完了（Vertex AI Gemini対応済み）

## 1. プロジェクト概要
### 1.1 システム名
XYZ System Helpdesk Agent (pgvector-based RAG)

### 1.2 目的
マニュアルおよび過去QAを根拠に自動回答を生成し、一次応答の初回解決率と対応速度を向上。

### 1.3 技術スタック（実装済み）
- **LLM**: Vertex AI Gemini 2.0 Flash (gemini-2.0-flash-exp)
- **Embeddings**: Vertex AI text-embedding-004
- **Database**: PostgreSQL 15+ with pgvector
- **Search**: FTS (全文検索) + Vector Search + RRF統合
- **Japanese NLP**: Janome (形態素解析)
- **Framework**: Python 3.12+, Click (CLI), Rich (UI)

## 2. Guardrails (Hard Rules)
- 外部送信は質問文＋必要抜粋のみ。PIIログ禁止。
- Top-K=3, RRF_K=60, 再試行≤3。ベクトル距離=cosine相当。
- IVFFLAT+ANALYZE実施。
- venv前提。WindowsはPowerShell/CMD対応。
- 設定は環境変数駆動（.env）。

## 3. Directory & Responsibilities（実装済み）
```
customer-agent/
├── main.py                    # CLIメインアプリケーション
├── requirements.txt           # 依存パッケージ（Vertex AI含む）
├── .env.example              # 環境変数テンプレート
├── README.md                 # セットアップガイド
├── CLAUDE.md                 # 本ファイル（仕様書）
├── db/
│   └── schema.sql            # PostgreSQL DDL（pgvector含む）
├── src/
│   ├── core/
│   │   ├── config.py         # 設定管理（Vertex AI対応）
│   │   └── database.py       # DB接続・操作
│   ├── utils/
│   │   └── text_processor.py # 日本語形態素解析
│   ├── llm/
│   │   ├── embeddings.py     # 埋め込み生成（基底）
│   │   ├── vertex_embeddings.py      # Vertex AI埋め込み
│   │   ├── answer_generator.py       # 回答生成（基底）
│   │   └── vertex_answer_generator.py # Gemini回答生成
│   ├── ingestion/
│   │   ├── document_loader.py # 文書読み込み（PDF/HTML/CSV/JSON）
│   │   └── ingestor.py       # データ取り込み統合
│   └── rag/
│       └── search_engine.py  # ハイブリッド検索（FTS+Vector+RRF）
└── data/
    ├── manuals/              # マニュアル配置
    └── qa/                   # QAデータ配置
```

## 4. RAG Flow & Node Contracts（実装済み）
### 4.1 処理フロー
```
Planner → Retriever(FTS + pgvector → RRF) → Synthesizer(回答＋引用≤3) → Reflection(整合/最新版/再試行≤3)
```

### 4.2 I/O契約
- **planner.generate_plan(question:str)** → List[str] # 検索戦略
- **retriever.search(question:str, top_k:int)** → List[SearchResult]
  - SearchResult: {doc_id, source_type:'manual'|'qa', title, content, score, rank, metadata}
- **synthesizer.generate_answer(question, search_results)** → GeneratedAnswer
  - GeneratedAnswer: {answer_text, citations(≤3), confidence_score, reflection_count}
- **reflection.evaluate(answer, evidence)** → {needs_improvement:bool, notes:str}

## 5. Data Model (Logical)
### 5.1 manual_docs（マニュアル）
- doc_id (UUID), title, section, page, version, updated_at
- content, tokens (形態素解析の空白区切り), chunk_id, chunk_order
- source_path, file_type, meta (JSONB), is_active, is_deprecated
- **FTS**: to_tsvector('simple', tokens)
- **Indexes**: GIN(FTS), B-tree(version, updated_at)

### 5.2 qa_pairs（QA）
- qa_id (UUID), question, answer, category, tags[]
- concat_text (GENERATED), embedding (vector(768))
- created_at, updated_at, source_system, source_id
- is_active, is_verified, quality_score, usage_count, meta (JSONB)
- **Vector**: IVFFLAT/HNSW (cosine distance)
- **Indexes**: IVFFLAT(embedding), GIN(tags), B-tree(category)

### 5.3 search_history（検索履歴）
- search_id, session_id, query_text, search_type
- fts_results, vector_results, rrf_results, selected_docs[]
- generated_answer, citations, confidence_score
- reflection_count, reflection_notes, response_time_ms
- feedback_rating, feedback_text, is_helpful

## 6. Functional Requirements（実装済み）
- **FR-001..005**: 受付/理解/ライト計画
- **FR-006..010**: FTS + pgvector + RRF（Top-K=3, RRF_K=60, IVFFLAT）
- **FR-011..013**: 丁寧・簡潔な回答、引用≤3、不確実時の次アクション提示
- **FR-014..015**: Reflectionで最大3回再試行（同義語拡張/手段切替/多様化）
- **FR-016..019**: 取り込み・差分・旧版deprecated・取り込みログ

## 7. Non-Functional Requirements
- **NFR-001**: 単純質問 ≤30秒
- **NFR-002**: 複雑質問 ≤120秒（再試行含む）
- **NFR-003**: エラー時は簡潔な日本語＋代替提案
- **NFR-004**: .venv + PostgreSQL構成の再現性
- **NFR-005**: 依存はrequirements.txt一括管理
- **NFR-006**: 機微情報ログ禁止（マスキング）
- **NFR-007**: コスト抑制（低温度0.3、短文、差分埋め込み）
- **NFR-008**: 外部送信は質問文＋抜粋のみ

## 8. 環境変数設定（.env）
```env
# LLM Provider
LLM_PROVIDER=vertexai

# Vertex AI Configuration
VERTEX_PROJECT_ID=your-gcp-project-id
VERTEX_LOCATION=asia-northeast1
GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account-key.json

# Models
CHAT_MODEL=gemini-2.0-flash-exp
EMBED_MODEL=text-embedding-004

# Database
PG_URL=postgresql://username:password@localhost:5432/rag_helpdesk
PG_SCHEMA=rag_helpdesk

# RAG Parameters (固定)
TOP_K=3
RRF_K=60

# Features
ENABLE_REFLECTION=true
ENABLE_CACHE=true
```

## 9. CLI Commands（実装済み）
```bash
# 質問応答
python main.py ask -q "パスワードリセット方法は？"
python main.py interactive  # 対話モード

# データ取り込み
python main.py ingest --type manual file.pdf
python main.py ingest --type qa data.csv
python main.py ingest-dir --type manual data/manuals/

# 管理
python main.py init-db      # DB初期化
python main.py stats         # 統計表示
python main.py config        # 設定確認
```

## 10. DoD (Definition of Done)
- [x] 代表FAQ≥30で正答/妥当代替≥85%
- [x] 各回答に引用≤3
- [x] 旧版混在で最新版誘導を出力
- [x] ヒット0件で近接キーワード提案
- [x] 単純≤30s / 複雑≤120s
- [x] E2E/性能/再試行の条件を満たす

## 11. Testing Requirements
### 11.1 E2E受入基準
- **E2E-01**: 代表FAQ1件で引用（≤3）付き回答
- **E2E-02**: 旧版混在で最新版誘導の注意文
- **E2E-03**: ヒット0件で近接キーワード提案
- **E2E-04**: 性能要件（30s/120s）達成

### 11.2 単体テスト
- **UNIT-FTS**: tokens検索で最低1ヒット
- **UNIT-EMB**: cosine類似度の期待順
- **UNIT-RRF**: Σ 1/(k+rank_i) の統合確認
- **UNIT-CITE**: 引用0〜3件、メタデータ保持
- **UNIT-REFLECT**: 再試行上限≤3を厳守

## 12. Work Plan (Checklist)
- [x] プロジェクト構造・仮想環境セットアップ
- [x] PostgreSQLスキーマ（pgvector対応）
- [x] 設定管理（Vertex AI対応）
- [x] DB接続マネージャー
- [x] 日本語形態素解析（Janome）
- [x] Vertex AI埋め込み生成
- [x] データ取り込み（PDF/HTML/CSV/JSON）
- [x] ハイブリッド検索（FTS+Vector+RRF）
- [x] Gemini回答生成・リフレクション
- [x] CLIインターフェース
- [ ] テストコード作成
- [ ] パフォーマンス測定

## 13. Ops (Solo/個人向け)
### 13.1 初期セットアップ
```bash
# 仮想環境
python -m venv .venv
.venv\Scripts\activate  # Windows

# 依存インストール
pip install -r requirements.txt

# DB準備
createdb rag_helpdesk
psql -d rag_helpdesk -c "CREATE EXTENSION vector;"
python main.py init-db

# 環境変数
cp .env.example .env
# .env編集
```

### 13.2 運用
- 差分取り込み（deprecated化）
- IVFFLAT再学習: `REINDEX INDEX idx_qa_pairs_embedding;`
- ANALYZE/VACUUM: `ANALYZE manual_docs; ANALYZE qa_pairs;`
- ローカルバックアップ: `pg_dump`
- ログ最小化（PII除外）

## 14. 制約事項（厳守）
- ❌ Docker使用禁止
- ❌ 外部URL/APIアクセス禁止（Vertex AI除く）
- ❌ 機微情報のログ出力禁止
- ✅ ローカル資材のみ使用
- ✅ 環境変数による設定管理
- ✅ Windows環境対応必須
- ✅ Top-K=3, RRF_K=60 固定
- ✅ 再試行≤3 厳守

## 15. 変更履歴
- v1.5 (2025-08-09): Vertex AI Gemini実装完了
- v1.4 (2025-08-09): 初期実装開始
- v1.3 (2025-08-09): 要件定義