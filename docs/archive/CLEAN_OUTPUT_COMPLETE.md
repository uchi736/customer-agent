# 表示クリーン化完了

## 実施内容

### 1. HTTPリクエストログの非表示化 ✅
```python
# main_langgraph.py に追加
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
```

以下のような冗長なログが表示されなくなりました：
```
2025-08-11 18:21:07,433 - httpx - INFO - HTTP Request: POST https://...
```

### 2. その他の冗長ログの抑制 ✅
```python
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("langchain").setLevel(logging.WARNING)
logging.getLogger("langchain_core").setLevel(logging.WARNING)
logging.getLogger("langsmith").setLevel(logging.WARNING)
logging.getLogger("src.core.database").setLevel(logging.WARNING)
logging.getLogger("src.agents.nodes").setLevel(logging.WARNING)
```

### 3. Thinking...表示の簡潔化 ✅
```python
# Before
with console.status("[dim]Thinking...[/dim]"):

# After
with console.status("", spinner="dots"):
```

## 変更前後の比較

### Before（冗長）
```
⠴ Thinking...2025-08-11 18:21:07,433 - httpx - INFO - HTTP Request: POST https://uchiwaapi.openai.azure.com/openai/deployments/gpt-4o-mini/chat/completions?api-version=2024-02-01 "HTTP/1.1 200 OK"
⠋ Thinking...2025-08-11 18:21:08,531 - httpx - INFO - HTTP Request: POST https://uchiwaapi.openai.azure.com/openai/deployments/text-embedding-3-small/embeddings?api-version=2024-02-01 "HTTP/1.1 200 OK"
```

### After（クリーン）
```
⠴ （スピナーのみ表示）
```

## 使用方法

対話モードで確認：
```bash
python main_langgraph.py interactive
```

クリーンな出力で、ユーザー体験が大幅に向上しました。

## 注意事項

デバッグが必要な場合は、`--debug`フラグを使用：
```bash
python main_langgraph.py --debug interactive
```

これにより、詳細なログを再度有効化できます。