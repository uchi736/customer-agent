# 動作確認コマンドリスト

## 1. 環境確認

### Python環境とパッケージ確認
```bash
# Python バージョン確認
python --version

# 仮想環境の確認
echo %VIRTUAL_ENV%  # Windows
echo $VIRTUAL_ENV   # Linux/Mac

# 重要パッケージのバージョン確認
python -c "import httpx; print(f'httpx: {httpx.__version__}')"
python -c "import langchain; print(f'langchain: {langchain.__version__}')"
python -c "import langgraph; print(f'langgraph: {langgraph.__version__}')"
python -c "import openai; print(f'openai: {openai.__version__}')"

# 依存関係の整合性チェック
pip check
```

### 環境変数の確認
```bash
# Windows
echo %LLM_PROVIDER%
echo %AZURE_OPENAI_ENDPOINT%
echo %CHAT_MODEL%

# Linux/Mac
echo $LLM_PROVIDER
echo $AZURE_OPENAI_ENDPOINT
echo $CHAT_MODEL

# .envファイルの確認（機密情報に注意）
python -c "from dotenv import load_dotenv; import os; load_dotenv(); print(f'Provider: {os.getenv(\"LLM_PROVIDER\")}'); print(f'Model: {os.getenv(\"CHAT_MODEL\")}')"
```

## 2. コード改善の検証

### 新モジュールのインポートテスト
```bash
# エラーハンドラーのテスト
python -c "from src.utils.error_handler import RAGError, with_retry, ErrorContext; print('Error handler: OK')"

# 基底クラスのテスト
python -c "from src.llm.base_generator import BaseAnswerGenerator, BasePlanGenerator; print('Base classes: OK')"

# 統一ジェネレーターのテスト
python -c "from src.llm.unified_generator import UnifiedAnswerGenerator, get_answer_generator; print('Unified generator: OK')"
```

### 改善テストの実行
```bash
# 改善専用テストの実行
python test_improvements.py

# 個別テスト機能の確認
python -c "from test_improvements import test_error_handler; test_error_handler()"
python -c "from test_improvements import test_base_classes; test_base_classes()"
```

## 3. データベース接続確認

### PostgreSQL接続テスト
```bash
# DB接続確認
python -c "from src.core.database import get_db_manager; db = get_db_manager(); db.initialize(); print('DB connection: OK')"

# pgvector拡張の確認
python -c "from src.core.database import get_db_manager; db = get_db_manager(); db.initialize(); result = db.execute_query('SELECT version()'); print(result)"
```

## 4. LangGraph動作確認

### LangGraphテストの実行
```bash
# LangGraph全体テスト
python test_langgraph.py

# グラフ作成の確認
python -c "from src.agents.rag_graph import create_rag_graph; graph = create_rag_graph(); print('Graph created:', graph)"

# ノード初期化の確認
python -c "from src.agents.nodes import RAGNodes; nodes = RAGNodes(); print('Nodes initialized')"
```

### LangGraph版CLIテスト
```bash
# ヘルプ表示
python main_langgraph.py --help

# 設定確認
python main_langgraph.py config

# 統計情報
python main_langgraph.py stats

# 簡単な質問（ドライラン）
python main_langgraph.py ask "テストです"
```

## 5. レガシー版動作確認

### 従来版CLIテスト
```bash
# ヘルプ表示
python main.py --help

# 設定確認
python main.py config

# DB初期化（注意：既存データが消える）
# python main.py init-db

# 統計情報
python main.py stats
```

## 6. エラーハンドリング検証

### リトライメカニズムのテスト
```python
# Python対話モードで実行
from src.utils.error_handler import with_retry, RetryConfig

@with_retry(config=RetryConfig(max_attempts=3, initial_delay=0.1))
def test_retry():
    import random
    if random.random() < 0.7:
        raise ValueError("Random error")
    return "Success"

# 数回実行してリトライ動作を確認
for i in range(5):
    try:
        result = test_retry()
        print(f"Attempt {i+1}: {result}")
    except:
        print(f"Attempt {i+1}: Failed")
```

### エラーコンテキストのテスト
```python
from src.utils.error_handler import ErrorContext

# エラーを発生させない場合
with ErrorContext("test operation", raise_on_error=False):
    print("Normal operation")

# エラーを発生させる場合
with ErrorContext("test operation", raise_on_error=False, default_return="default"):
    raise ValueError("Test error")
print("Continued after error")
```

## 7. 統合テスト

### エンドツーエンドテスト（軽量版）
```bash
# テスト質問での動作確認
python -c "
from src.rag.search_engine import RAGSearchEngine
from src.llm.unified_generator import get_answer_generator

# 初期化
search = RAGSearchEngine()
generator = get_answer_generator()

# テスト検索
results = search.search('パスワードリセット', top_k=3)
print(f'Search results: {len(results)} found')

# テスト回答生成（検索結果があれば）
if results:
    answer = generator.generate_answer('パスワードリセット方法は？', results)
    print(f'Answer generated: {answer.answer_text[:100]}...')
"
```

## 8. パフォーマンス確認

### 処理時間測定
```bash
# インポート時間の測定
python -m timeit -n 1 -r 1 "from src.agents.rag_graph import create_rag_graph"

# 基本動作の速度確認
python -c "
import time
start = time.time()
from src.llm.unified_generator import get_answer_generator
gen = get_answer_generator()
print(f'Generator initialization: {time.time() - start:.2f}s')
"
```

## 9. トラブルシューティング用

### デバッグモードでの実行
```bash
# 詳細ログ出力
set PYTHONPATH=%cd%  # Windows
export PYTHONPATH=$PWD  # Linux/Mac

python -u -m pdb main.py config  # デバッガー付き実行
```

### 依存関係の問題解決
```bash
# 依存関係の再インストール
pip install --upgrade -r requirements.txt

# 特定パッケージの再インストール
pip uninstall httpx -y && pip install "httpx==0.27.2"

# キャッシュクリア
pip cache purge
```

## 10. 本番相当のテスト

### 実際の質問でテスト（データがある場合）
```bash
# インタラクティブモード
python main_langgraph.py interactive

# 単発質問
python main_langgraph.py ask "パスワードをリセットする方法を教えてください"

# ストリーミングモード
python main_langgraph.py ask "システムの使い方" --stream

# セッション付き
python main_langgraph.py ask "ログインできません" --session-id test-session-001
```

## 注意事項

1. **データベース接続**: PostgreSQLが起動していることを確認
2. **環境変数**: `.env`ファイルが正しく設定されていることを確認
3. **初回実行**: `python main.py init-db`でDBスキーマを作成（既存データは削除される）
4. **APIキー**: LLMプロバイダーのAPIキーが有効であることを確認
5. **メモリ使用**: 大量データの場合、メモリ使用量に注意

## 実行順序の推奨

1. 環境確認（セクション1）
2. コード改善の検証（セクション2）
3. データベース接続確認（セクション3）
4. 基本動作テスト（セクション4, 5）
5. エラーハンドリング検証（セクション6）
6. 統合テスト（セクション7）
7. 本番相当のテスト（セクション10）

## エラーが発生した場合

各コマンドでエラーが発生した場合は、以下を確認：
- エラーメッセージの詳細
- 関連する環境変数
- 依存パッケージのバージョン
- ログファイル（存在する場合）