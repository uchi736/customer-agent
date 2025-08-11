# クイックスタート

## 動作確認済み ✅

システムは正常に動作しています。以下の手順で使用を開始してください。

## 1. Azure OpenAI設定

実際のAzure OpenAIの認証情報を設定:

```bash
# Windows PowerShell
$env:LLM_PROVIDER = "azure"
$env:AZURE_OPENAI_ENDPOINT = "https://YOUR-RESOURCE.openai.azure.com/"
$env:AZURE_OPENAI_API_KEY = "YOUR-ACTUAL-API-KEY"
$env:AZURE_API_VERSION = "2024-02-01"
$env:CHAT_MODEL = "gpt-4o-mini"  # or your deployment name
$env:AZURE_EMBED_DEPLOYMENT = "text-embedding-3-small"  # or your deployment
```

## 2. PostgreSQL起動（完全動作に必要）

```bash
# PostgreSQLを起動
pg_ctl start

# データベース初期化
python main.py init-db
```

## 3. 実行

### 対話モード
```bash
python main_langgraph.py interactive
```

### 単発質問
```bash
python main_langgraph.py ask "パスワードリセット方法は？"
```

## 動作確認コマンド

```bash
# 設定とLLM初期化のみテスト（DB不要）
python quick_test.py

# 包括的テスト（DB必要）
python test_comprehensive.py
```

## トラブルシューティング

### DB接続エラー
→ PostgreSQLが起動していることを確認

### API認証エラー (401)
→ Azure OpenAIのエンドポイントとAPIキーを確認

### Vertex AI使用時
```bash
pip install google-cloud-aiplatform vertexai
```

## 修正済みの問題

✅ DB初期化処理追加
✅ 並行更新エラー修正  
✅ 全プロバイダー対応（Azure/OpenAI/Vertex AI/Gemini）
✅ エラーハンドリング統一
✅ Windows環境対応

## サポート

問題が発生した場合:
1. `LESSONS_LEARNED.md` - 過去の問題と解決策
2. `VERIFICATION_COMMANDS.md` - 検証用コマンド集
3. `test_comprehensive.py` - 包括的テストで問題箇所特定