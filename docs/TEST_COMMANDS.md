# 動作確認コマンド集

## 1. 環境設定の確認

### 現在のプロバイダー確認
```bash
python -c "from src.core.config import get_settings; s = get_settings(); print(f'Provider: {s.llm.provider}')"
```

### 利用可能なプロバイダーのチェック
```bash
python -c "
from src.core.config import get_settings
settings = get_settings()
print(f'Current provider: {settings.llm.provider}')
print(f'Azure configured: {bool(settings.llm.azure_endpoint)}')
print(f'OpenAI configured: {bool(settings.llm.api_key)}')
print(f'Vertex configured: {bool(settings.llm.vertex_project_id)}')
"
```

## 2. コード改善の動作確認

### 改善テストの実行
```bash
# 全テスト実行
python test_improvements.py

# エラーハンドリングのみテスト
python -c "from test_improvements import test_error_handler; test_error_handler()"

# 基底クラスのみテスト
python -c "from test_improvements import test_base_classes; test_base_classes()"
```

### 統一Generatorの確認
```bash
python -c "
from src.llm.unified_generator import get_answer_generator
try:
    gen = get_answer_generator()
    print(f'Generator created: {type(gen).__name__}')
except Exception as e:
    print(f'Error: {e}')
"
```

## 3. エラーハンドリングの動作確認

### リトライメカニズムのテスト
```bash
python -c "
from src.utils.error_handler import with_retry, RetryConfig
import random

call_count = 0

@with_retry(config=RetryConfig(max_attempts=3, initial_delay=0.1))
def test_func():
    global call_count
    call_count += 1
    print(f'Attempt {call_count}')
    if call_count < 3:
        raise ValueError('Test error')
    return 'Success'

try:
    result = test_func()
    print(f'Result: {result}')
except Exception as e:
    print(f'Failed: {e}')
"
```

### ErrorContextのテスト
```bash
python -c "
from src.utils.error_handler import ErrorContext

# 正常ケース
with ErrorContext('test operation', raise_on_error=False):
    print('Normal operation completed')

# エラーケース（エラーを抑制）
with ErrorContext('error operation', raise_on_error=False, default_return='default'):
    raise ValueError('Test error')
print('Continued after error')
"
```

## 4. レガシー版の動作確認

### 設定確認
```bash
python main.py config
```

### 統計情報表示
```bash
python main.py stats
```

### データベース接続テスト
```bash
python -c "
from src.core.database import get_db_manager
try:
    db = get_db_manager()
    db.initialize()
    print('Database connection: OK')
except Exception as e:
    print(f'Database error: {e}')
"
```

## 5. LangGraph版の動作確認（Azure設定が必要）

### 環境変数を一時的にAzureに設定
```bash
# Windows PowerShell
$env:LLM_PROVIDER="azure"
$env:AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
$env:AZURE_OPENAI_API_KEY="your-api-key"
$env:CHAT_MODEL="gpt-4o-mini"

# Linux/Mac
export LLM_PROVIDER="azure"
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
export AZURE_OPENAI_API_KEY="your-api-key"
export CHAT_MODEL="gpt-4o-mini"
```

### LangGraphテスト実行
```bash
python test_langgraph.py
```

### LangGraph CLIテスト
```bash
# ヘルプ表示
python main_langgraph.py --help

# 設定確認
python main_langgraph.py config

# グラフ情報表示
python main_langgraph.py graph-info
```

## 6. パッケージ依存関係の確認

### インストール済みパッケージ確認
```bash
pip list | grep -E "langchain|langgraph|httpx|openai"
```

### 依存関係の整合性チェック
```bash
pip check
```

### httpxバージョン確認（重要）
```bash
python -c "import httpx; print(f'httpx version: {httpx.__version__}')"
# 0.27.2であることを確認
```

## 7. トラブルシューティング

### Vertex AIエラーの場合
```bash
# .envファイルを編集してLLM_PROVIDERを変更
# または環境変数で上書き
set LLM_PROVIDER=azure  # Windows
export LLM_PROVIDER=azure  # Linux/Mac
```

### 文字化けエラーの場合（Windows）
```bash
# コマンドプロンプトで実行
chcp 65001

# PowerShellで実行
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
```

### メモリエラーの場合
```bash
# メモリを無効化してテスト
python main_langgraph.py ask "test" --no-memory
```

## 8. 統合テスト（簡易版）

### 基本的な動作確認スクリプト
```python
# test_basic.py として保存
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def test_all():
    print("1. Testing imports...")
    try:
        from src.utils.error_handler import RAGError
        from src.llm.base_generator import BaseAnswerGenerator
        from src.llm.unified_generator import get_answer_generator
        print("   [OK] All imports successful")
    except ImportError as e:
        print(f"   [FAIL] Import error: {e}")
        return False
    
    print("2. Testing configuration...")
    try:
        from src.core.config import get_settings
        settings = get_settings()
        print(f"   Provider: {settings.llm.provider}")
        print("   [OK] Configuration loaded")
    except Exception as e:
        print(f"   [FAIL] Config error: {e}")
        return False
    
    print("3. Testing database...")
    try:
        from src.core.database import get_db_manager
        db = get_db_manager()
        print("   [OK] Database manager created")
    except Exception as e:
        print(f"   [WARN] Database not configured: {e}")
    
    return True

if __name__ == "__main__":
    success = test_all()
    sys.exit(0 if success else 1)
```

実行：
```bash
python test_basic.py
```

## 9. 推奨テスト順序

1. **環境確認** (セクション1)
   - プロバイダー設定の確認
   
2. **基本動作** (セクション2)
   - test_improvements.py の実行
   
3. **エラーハンドリング** (セクション3)
   - リトライとErrorContextの動作確認
   
4. **レガシー版** (セクション4)
   - main.py config で設定確認
   
5. **依存関係** (セクション6)
   - pip check とhttpxバージョン確認

## 注意事項

- Vertex AIを使用する場合は、LangGraph版のノードにVertex AI対応を追加する必要があります
- Azure OpenAIを使用する場合は、有効なAPIキーとエンドポイントが必要です
- PostgreSQLが起動していることを確認してください
- 初回実行時は `python main.py init-db` でデータベースを初期化してください