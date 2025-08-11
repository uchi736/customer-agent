# XYZ System Helpdesk Agent - Technical Documentation

## 更新履歴
- **2025-08-11**: コード改善実施（エラーハンドリング統一、基底クラス作成、Generator統合）
- **2025-08-09**: LangGraph/LangChain統合
- **2025-08-09**: 初期実装

## アーキテクチャ概要

### システム構成

```
┌──────────────────────────────────────────────────┐
│                   User Interface                  │
│              (CLI / Rich Console)                 │
└──────────────────────────────────────────────────┘
                         │
                    ┌────┴────┐
                    ▼         ▼
┌──────────────────────────────────────────────────┐
│            Main Application Layer                 │
│   main.py (Legacy)  │  main_langgraph.py (New)   │
└──────────────────────────────────────────────────┘
                         │
┌──────────────────────────────────────────────────┐
│              Unified Core Modules                 │
├────────────────┬──────────────┬─────────────────┤
│  RAG Engine    │  LLM Layer   │  Data Ingestion │
│  (search)      │  (unified)   │  (loaders)      │
└────────────────┴──────────────┴─────────────────┘
                         │
┌──────────────────────────────────────────────────┐
│               PostgreSQL + pgvector               │
│          (Vector DB + Full Text Search)           │
└──────────────────────────────────────────────────┘
```

## コンポーネント詳細

### 1. Core Components

#### 1.1 Configuration Management (`src/core/config.py`)
- **責務**: 環境変数とデフォルト設定の管理
- **設定優先順位**:
  1. 環境変数（.env）
  2. デフォルト値
- **プロバイダー判定ロジック**:
  ```python
  if LLM_PROVIDER set → use specified provider
  elif VERTEX_PROJECT_ID exists → use vertexai
  elif OPENAI_API_KEY exists → use openai
  elif AZURE_OPENAI_API_KEY exists → use azure
  ```

#### 1.2 Database Manager (`src/core/database.py`)
- **接続プール管理**: SQLAlchemy使用
- **pgvector対応**: Vector型サポート
- **トランザクション管理**: セッション管理とロールバック処理

### 2. LLM Layer（改善版）

#### 2.1 統一アーキテクチャ
- **基底クラス** (`src/llm/base_generator.py`)
  - `BaseAnswerGenerator`: 全Answer Generatorの抽象基底
  - `BasePlanGenerator`: 計画生成の抽象基底
  - 共通メソッド: `_build_context()`, `_extract_citations()`, `_calculate_confidence()`
  
- **統一実装** (`src/llm/unified_generator.py`)
  - `UnifiedAnswerGenerator`: 全プロバイダー対応の統一実装
  - `UnifiedPlanGenerator`: 検索計画生成の統一実装
  - プロバイダー自動判定とフォールバック

- **レガシー実装** (後方互換性維持)
  - `src/llm/answer_generator.py`: 従来のAzure/OpenAI実装
  - `src/llm/vertex_answer_generator.py`: Vertex AI専用
  - `src/llm/gemini_answer_generator.py`: Gemini API専用

#### 2.2 エラーハンドリング統一化 (`src/utils/error_handler.py`)
- **リトライデコレーター**: `@with_retry()`
  - 指数バックオフ
  - ジッター付き遅延
  - 最大試行回数設定可能
- **エラー階層**:
  - `RAGError` (基底)
  - `LLMError`, `EmbeddingError`, `SearchError`, `DatabaseError`, `ValidationError`
- **ErrorContext**: コンテキストマネージャーでエラー処理

#### 2.3 Embeddings (`src/llm/embeddings.py`, `src/llm/azure_embeddings.py`)
- **Azure優先**: USE_AZURE_EMBEDDINGS=trueで自動切り替え
- **ベクトル次元**: 1536 (text-embedding-3-small) / 768 (text-embedding-004)
- **トークン制限**: 8191トークン
- **httpx互換性**: 0.27.x必須（0.28.x非互換）

### 3. RAG Engine

#### 3.1 Search Engine (`src/rag/search_engine.py`)
- **ハイブリッド検索アルゴリズム**:
  ```
  1. FTS (Full Text Search)
     - 日本語形態素解析（Janome）
     - PostgreSQL to_tsvector使用
  
  2. Vector Search
     - コサイン類似度
     - pgvector <=> オペレーター
  
  3. RRF (Reciprocal Rank Fusion)
     - スコア = Σ 1/(k + rank_i)
     - k = 60 (固定)
  ```

#### 3.2 検索パラメータ
- **TOP_K**: 3（最終結果数）
- **RRF_K**: 60（RRF定数）
- **距離メトリック**: コサイン類似度

## RAGシステム処理フロー

### LangGraph実装（新バージョン）

本システムは2つの実装バージョンがあります：
1. **従来版** (`main.py`) - 通常のPython関数で実装
2. **LangGraph版** (`main_langgraph.py`) - LangGraphとLangChainを使用した新実装

### LangGraph版の処理フロー

```mermaid
graph TD
    Start([ユーザー質問]) --> Planner[プランナーノード]
    
    Planner --> FTSRetriever[FTS検索ノード]
    Planner --> VectorRetriever[ベクトル検索ノード]
    
    FTSRetriever --> RRFFusion[RRF統合ノード]
    VectorRetriever --> RRFFusion
    
    RRFFusion --> Synthesizer[回答生成ノード]
    
    Synthesizer --> ReflectionCheck{リフレクション判定}
    
    ReflectionCheck -->|要改善| Reflection[リフレクションノード]
    ReflectionCheck -->|OK| End([最終回答])
    
    Reflection -->|再試行 ≤3| Planner
    Reflection -->|再試行 >3| End
```

### 処理ステップ詳細（ノードとして表現）

注: 以下の「ノード」は概念的な処理ステップを表しており、実際のコードでは
`SearchEngine`クラスや`AnswerGenerator`クラスのメソッドとして実装されています。

#### 1. **プランナーノード (Planner)**
- **入力**: ユーザーの質問文字列
- **処理**: 
  - 質問の意図解析
  - 検索キーワード抽出
  - 検索戦略の決定（FTS重視/ベクトル重視/両方）
- **出力**: 検索計画（SearchPlan）
  ```python
  SearchPlan = {
      "keywords": List[str],
      "search_strategy": "fts" | "vector" | "hybrid",
      "confidence": float
  }
  ```

#### 2. **FTS検索ノード (FTSRetriever)**
- **入力**: SearchPlan.keywords
- **処理**:
  - 日本語形態素解析（Janome使用）
  - PostgreSQL全文検索クエリ実行
  - スコアリング
- **出力**: FTSResults
  ```python
  FTSResults = List[{
      "doc_id": UUID,
      "content": str,
      "score": float,
      "rank": int,
      "source": "manual" | "qa"
  }]
  ```

#### 3. **ベクトル検索ノード (VectorRetriever)**
- **入力**: 質問文字列
- **処理**:
  - Azure OpenAIで埋め込みベクトル生成
  - pgvectorでコサイン類似度検索
  - 距離ベースのスコアリング
- **出力**: VectorResults（FTSResultsと同じ構造）

#### 4. **RRF統合ノード (RRFFusion)**
- **入力**: FTSResults + VectorResults
- **処理**:
  ```python
  def rrf_score(doc, k=60):
      score = 0
      for rank_list in [fts_ranks, vector_ranks]:
          if doc in rank_list:
              rank = rank_list.index(doc) + 1
              score += 1 / (k + rank)
      return score
  ```
- **出力**: 統合検索結果（上位3件）

#### 5. **回答生成ノード (Synthesizer)**
- **入力**: 統合検索結果 + 元の質問
- **処理**:
  - プロンプト構築
  - Azure OpenAI (gpt-4o-mini) で回答生成
  - 引用リンク付与（最大3件）
- **出力**: GeneratedAnswer
  ```python
  GeneratedAnswer = {
      "answer_text": str,
      "citations": List[Citation],
      "confidence_score": float,
      "reflection_needed": bool
  }
  ```

#### 6. **リフレクションノード (Reflection)**
- **入力**: GeneratedAnswer + 検索結果
- **処理**:
  - 回答の整合性チェック
  - 情報の最新性確認
  - 改善点の特定
- **出力**: ReflectionResult
  ```python
  ReflectionResult = {
      "needs_improvement": bool,
      "improvement_strategy": str,
      "retry_count": int
  }
  ```

### エッジの条件分岐

#### 条件付きエッジ (Conditional Edges)
```python
# リフレクション判定ロジック
def should_reflect(answer: GeneratedAnswer) -> bool:
    return (
        answer.confidence_score < 0.7 or
        answer.reflection_needed or
        len(answer.citations) == 0
    )

# 再試行判定ロジック
def should_retry(reflection: ReflectionResult) -> bool:
    return (
        reflection.needs_improvement and 
        reflection.retry_count <= 3
    )
```

### 状態管理（State）

システム全体の状態は以下のように管理されます：

```python
class RAGState:
    query: str                    # 元の質問
    search_plan: SearchPlan        # 検索計画
    fts_results: List[SearchResult]
    vector_results: List[SearchResult]
    rrf_results: List[SearchResult]
    generated_answer: GeneratedAnswer
    reflection_count: int = 0
    reflection_notes: List[str] = []
    session_id: UUID
    response_time_ms: int
```

## LangGraph版の実装詳細

### 主要コンポーネント

#### 1. StateGraph (`src/agents/rag_graph.py`)
```python
from langgraph.graph import StateGraph, END

# グラフの作成と設定
graph = StateGraph(RAGState)
graph.add_node("planner", nodes.plan_search)
graph.add_conditional_edges("planner", determine_search_strategy, {...})
```

#### 2. RAGNodes (`src/agents/nodes.py`)
- `@traceable`デコレータでLangSmithトレーシング
- 各ノードは状態を受け取り、更新された状態を返す

#### 3. LangChain統合 (`src/chains/`)
- `HybridRetriever`: カスタムRetriever実装
- `AnswerGenerationChain`: 構造化回答生成
- `ReflectionChain`: 品質改善チェーン

### LangSmith統合

環境変数設定：
```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-api-key
LANGSMITH_PROJECT=rag-helpdesk
```

トレーシング機能：
- 全ノード実行の可視化
- レイテンシ分析
- エラートラッキング
- A/Bテスト支援

### 従来版の実装構造

従来版のシステムでは、以下のようなクラス構造で実装されています：

```python
# src/rag/search_engine.py - 実際の実装の簡略版
class SearchEngine:
    def search(self, query: str, search_type: str = "hybrid") -> List[SearchResult]:
        # プラン生成
        if hasattr(self.answer_generator, 'generate_plan'):
            plan = self.answer_generator.generate_plan(query)
        
        # 検索実行
        if search_type in ["hybrid", "fts"]:
            fts_results = self._search_fts(query)
        if search_type in ["hybrid", "vector"]:
            vector_results = self._search_vector(query)
        
        # RRF統合
        if search_type == "hybrid":
            final_results = self._apply_rrf(fts_results, vector_results)
        
        return final_results

# src/llm/answer_generator.py - 実際の実装の簡略版  
class AnswerGenerator:
    def generate_answer(self, query: str, search_results: List[SearchResult]) -> GeneratedAnswer:
        # 回答生成
        answer = self._call_llm(query, search_results)
        
        # リフレクション
        if self.enable_reflection:
            answer = self._reflect_and_improve(answer, search_results)
        
        return answer
```

### 概念的な処理フロー（LangGraphを使った場合のイメージ）

もしLangGraphを使って実装した場合、以下のような構造になるでしょう：

```python
# これは実際のコードではなく、概念的な例です
from langgraph.graph import StateGraph, END

async def rag_pipeline_with_langgraph(query: str) -> str:
    state = RAGState(query=query)
    
    # ノード1: プランニング
    state.search_plan = await planner_node(state.query)
    
    # ノード2&3: 並列検索
    state.fts_results, state.vector_results = await gather(
        fts_retriever_node(state.search_plan),
        vector_retriever_node(state.query)
    )
    
    # ノード4: RRF統合
    state.rrf_results = rrf_fusion_node(
        state.fts_results, 
        state.vector_results
    )
    
    # ノード5: 回答生成
    state.generated_answer = synthesizer_node(
        state.query,
        state.rrf_results
    )
    
    # 条件分岐: リフレクション判定
    while should_reflect(state.generated_answer):
        if state.reflection_count >= 3:
            break
            
        # ノード6: リフレクション
        reflection = reflection_node(state)
        state.reflection_count += 1
        state.reflection_notes.append(reflection.improvement_strategy)
        
        # 改善された検索戦略で再実行
        state = await rag_pipeline(query)  # 再帰的に実行
    
    return state.generated_answer.answer_text
```

### データフローの特徴

1. **並列処理**: FTS検索とベクトル検索は並列実行可能
2. **フィードバックループ**: リフレクションによる最大3回の改善サイクル
3. **早期終了**: 信頼度が高い場合はリフレクションをスキップ
4. **状態保持**: 全ての中間結果が`search_history`テーブルに保存される

### 4. Data Ingestion

#### 4.1 Document Loader (`src/ingestion/document_loader.py`)
- **対応フォーマット**:
  - PDF: PyPDF2使用
  - HTML: BeautifulSoup4使用
  - CSV/JSON: pandas使用
- **チャンキング戦略**:
  - チャンクサイズ: 1000文字
  - オーバーラップ: 200文字

#### 4.2 Ingestor (`src/ingestion/ingestor.py`)
- **バッチ処理**: 100件単位
- **重複検出**: コンテンツハッシュ使用
- **バージョン管理**: 旧版自動deprecated化

## データベーススキーマ

### manual_docs テーブル
```sql
CREATE TABLE manual_docs (
    doc_id UUID PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    tokens TEXT,  -- 形態素解析済み
    embedding vector(1536),
    chunk_id TEXT,
    chunk_order INTEGER,
    version TEXT,
    updated_at TIMESTAMP,
    is_active BOOLEAN DEFAULT true,
    is_deprecated BOOLEAN DEFAULT false,
    meta JSONB
);

-- インデックス
CREATE INDEX idx_manual_docs_fts ON manual_docs 
  USING GIN(to_tsvector('simple', tokens));
CREATE INDEX idx_manual_docs_version ON manual_docs(version, updated_at);
```

### qa_pairs テーブル
```sql
CREATE TABLE qa_pairs (
    qa_id UUID PRIMARY KEY,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    category TEXT,
    tags TEXT[],
    concat_text TEXT GENERATED ALWAYS AS (question || ' ' || answer) STORED,
    embedding vector(1536),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT true,
    quality_score FLOAT,
    usage_count INTEGER DEFAULT 0,
    meta JSONB
);

-- インデックス
CREATE INDEX idx_qa_pairs_embedding ON qa_pairs 
  USING ivfflat(embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX idx_qa_pairs_tags ON qa_pairs USING GIN(tags);
CREATE INDEX idx_qa_pairs_category ON qa_pairs(category);
```

### search_history テーブル
```sql
CREATE TABLE search_history (
    search_id UUID PRIMARY KEY,
    session_id UUID,
    query_text TEXT NOT NULL,
    search_type TEXT,
    fts_results JSONB,
    vector_results JSONB,
    rrf_results JSONB,
    selected_docs TEXT[],
    generated_answer TEXT,
    citations JSONB,
    confidence_score FLOAT,
    reflection_count INTEGER,
    reflection_notes TEXT,
    response_time_ms INTEGER,
    feedback_rating INTEGER,
    feedback_text TEXT,
    is_helpful BOOLEAN,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

## パフォーマンス最適化

### 1. インデックス戦略
- **IVFFLAT**: lists=100で初期化、データ量に応じて調整
- **GIN**: 全文検索とタグ検索で使用
- **B-tree**: カテゴリ、バージョン、日付での絞り込み

### 2. クエリ最適化
```sql
-- 統計情報の更新
ANALYZE manual_docs;
ANALYZE qa_pairs;

-- IVFFLAT再構築（月次推奨）
REINDEX INDEX idx_qa_pairs_embedding;

-- VACUUM（週次推奨）
VACUUM ANALYZE manual_docs;
VACUUM ANALYZE qa_pairs;
```

### 3. 接続プール設定
- **pool_size**: 10
- **max_overflow**: 20
- **pool_pre_ping**: True（接続確認）

## セキュリティ考慮事項

### 1. APIキー管理
- 環境変数経由での管理
- .envファイルはgitignore対象
- Azure Key Vaultとの統合推奨

### 2. データ保護
- PII（個人識別情報）のマスキング
- ログ出力時の機密情報除外
- SSL/TLS接続必須

### 3. アクセス制御
- データベース: ロールベース権限
- API: レート制限実装推奨

## トラブルシューティング

### 問題1: httpx関連エラー
```
TypeError: Client.__init__() got an unexpected keyword argument 'proxies'
```
**原因**: OpenAI SDK 1.35.x と httpx 0.28.x の非互換性
**解決方法**:
```bash
pip uninstall httpx
pip install "httpx==0.27.2"
```

### 問題2: Azure OpenAIデプロイメントエラー
```
DeploymentNotFound: The API deployment for this resource does not exist
```
**原因**: 間違ったデプロイメント名
**解決方法**:
1. `python list_azure_models.py`で利用可能なデプロイメント確認
2. .envのCHAT_MODEL設定を更新

### 問題3: Windows文字化け
```
UnicodeEncodeError: 'cp932' codec can't encode character
```
**原因**: Windowsコンソールのエンコーディング
**解決方法**:
```bash
chcp 65001
```
または、main.pyの冒頭で自動設定済み

### 問題4: pgvector拡張エラー
```
could not open extension control file "vector.control"
```
**原因**: pgvector未インストール
**解決方法**:
```bash
# Ubuntu/Debian
sudo apt-get install postgresql-15-pgvector

# MacOS
brew install pgvector

# Windows
# pgvector公式サイトからダウンロード
```

## モニタリングとログ

### ログレベル
- **DEBUG**: 詳細なデバッグ情報
- **INFO**: 通常の処理フロー
- **WARNING**: 警告（処理継続可能）
- **ERROR**: エラー（処理停止）

### 主要メトリクス
- 検索レイテンシ
- 回答生成時間
- 信頼度スコア
- リフレクション回数
- ユーザーフィードバック

## 開発ガイドライン

### コーディング規約
- **PEP 8準拠**
- **型ヒント使用**
- **docstring必須**（Google Style）

### テスト戦略
- **単体テスト**: pytest使用
- **統合テスト**: E2Eシナリオ
- **性能テスト**: 30秒/120秒基準

### バージョン管理
- **セマンティックバージョニング**
- **変更履歴**: CHANGELOG.md
- **破壊的変更**: メジャーバージョンアップ

## 今後の拡張予定

1. **マルチモーダル対応**
   - 画像を含むマニュアルの処理
   - スクリーンショット検索

2. **高度な検索機能**
   - セマンティック検索の改善
   - コンテキスト考慮型ランキング

3. **運用機能強化**
   - Web UI追加
   - バッチ処理の並列化
   - キャッシュ機構の実装

## 参考資料

- [pgvector公式ドキュメント](https://github.com/pgvector/pgvector)
- [Azure OpenAI Service](https://learn.microsoft.com/azure/ai-services/openai/)
- [OpenAI Python SDK](https://github.com/openai/openai-python)
- [PostgreSQL Full Text Search](https://www.postgresql.org/docs/current/textsearch.html)

---
最終更新: 2025-08-11
バージョン: 1.0.0