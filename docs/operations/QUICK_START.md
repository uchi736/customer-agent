# クイックスタートガイド

## 現在の状況と解決策

### 問題
- Vertex AIが設定されているが、必要なパッケージ（google-cloud-aiplatform）がインストールされていない
- LangGraph版がVertex AI未対応だった → **解決済み✓**

### 解決策（3つの選択肢）

## Option 1: Azure OpenAIに切り替える（推奨・最速）

```bash
# Windows コマンドプロンプト
set LLM_PROVIDER=azure
set AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
set AZURE_OPENAI_API_KEY=your-actual-key-here
set CHAT_MODEL=gpt-4o-mini

# 動作確認
python main_langgraph.py ask "テスト質問"
```

## Option 2: OpenAIに切り替える

```bash
# Windows コマンドプロンプト
set LLM_PROVIDER=openai
set OPENAI_API_KEY=sk-your-key-here
set CHAT_MODEL=gpt-3.5-turbo

# 動作確認
python main_langgraph.py ask "テスト質問"
```

## Option 3: Vertex AIパッケージをインストール

```bash
# Vertex AI関連パッケージをインストール
pip install google-cloud-aiplatform vertexai langchain-google-vertexai

# 認証設定
set GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account-key.json

# 動作確認
python main_langgraph.py ask "テスト質問"
```

## 実装済みの改善内容

### ✅ 完了したタスク

1. **エラーハンドリング統一化**
   - `src/utils/error_handler.py` - リトライ機構付き
   - 指数バックオフ、ジッター実装

2. **基底クラス作成**
   - `src/llm/base_generator.py` - 全Generator共通化
   - `BaseAnswerGenerator`, `BasePlanGenerator`

3. **統一Generator実装**
   - `src/llm/unified_generator.py` - マルチプロバイダー対応
   - Azure/OpenAI/Vertex AI/Gemini統合

4. **LangGraph対応強化**
   - `src/agents/nodes.py` - 全プロバイダー対応
   - Checkpointer設定修正
   - フォールバック機構追加

5. **requirements.txt更新**
   - LangChain/LangGraph最新版
   - httpx 0.27.2固定（OpenAI SDK互換性）

## 動作確認コマンド

### 1. 設定確認
```bash
# 現在のプロバイダー確認
python -c "from src.core.config import get_settings; print(get_settings().llm.provider)"

# 改善テスト実行
python test_improvements.py

# モック環境テスト
python test_with_mock.py
```

### 2. 実動作テスト（API設定後）
```bash
# インタラクティブモード
python main_langgraph.py interactive

# 単発質問
python main_langgraph.py ask "パスワードリセット方法"

# ストリーミング
python main_langgraph.py ask "ヘルプ" --stream
```

## トラブルシューティング

### "Provider vertexai not available"エラー
→ Option 1, 2, 3のいずれかを実行

### httpx互換性エラー
```bash
pip install "httpx==0.27.2"
```

### 文字化け（Windows）
```bash
chcp 65001
```

### メモリ/Checkpointerエラー
→ 修正済み。最新コードを使用してください

## 実行例（Azure設定後）

```bash
C:\work\agent\customer-agent> set LLM_PROVIDER=azure
C:\work\agent\customer-agent> set AZURE_OPENAI_API_KEY=your-key
C:\work\agent\customer-agent> python main_langgraph.py interactive

╭────────────────── Welcome ──────────────────╮
│ Interactive RAG Mode                        │
│ Session: abc-123-456                        │
│ Memory: Enabled                             │
│ Type 'exit' or 'quit' to end               │
╰─────────────────────────────────────────────╯

You: パスワードをリセットしたい
Assistant: パスワードのリセット方法は以下の通りです...
```

## まとめ

コード改善は完了しています。動作させるには：
1. **Azure/OpenAIのAPIキーを設定**（最速）
2. または**Vertex AIパッケージをインストール**

すべての改善（エラーハンドリング、基底クラス、マルチプロバイダー対応）は実装済みです。