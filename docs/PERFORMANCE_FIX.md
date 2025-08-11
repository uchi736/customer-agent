# パフォーマンス改善ガイド

## 問題: レスポンスが遅い（約40秒）

### 原因
リフレクションループが過剰に実行され、約20回のAPI呼び出しが発生

### 詳細
```
通常フロー（リフレクション無効）: 約5-10秒
- planner: 1回
- search: 2回（FTS + Vector）  
- generate: 1回
合計: 4-5回のAPI呼び出し

現在のフロー（リフレクション有効）: 約40秒
- 初回実行: 4-5回
- リフレクション1回目: 4-5回
- リフレクション2回目: 4-5回  
- リフレクション3回目: 4-5回
合計: 約20回のAPI呼び出し
```

## 解決方法

### 方法1: リフレクション無効化（推奨）

```bash
# Windows PowerShell
$env:ENABLE_REFLECTION = "false"
python main_langgraph.py interactive

# または
disable_reflection.bat
```

### 方法2: データベースにデータを投入

```bash
# サンプルデータ投入
python main.py ingest --type manual data/manuals/sample.pdf
python main.py ingest --type qa data/qa/sample.csv
```

データがあれば適切なスコアが得られ、リフレクションが減少します。

### 方法3: 信頼度しきい値を調整

`src/agents/nodes.py`の`check_reflection`メソッドで：
```python
# 0.7 → 0.3 に変更（リフレクションを減らす）
if answer.confidence_score < 0.3:
    should_reflect = True
```

## パフォーマンス比較

| 設定 | 応答時間 | API呼び出し数 | 推奨度 |
|------|----------|---------------|--------|
| リフレクション無効 | 5-10秒 | 4-5回 | ⭐⭐⭐ |
| リフレクション有効（データあり） | 10-15秒 | 5-8回 | ⭐⭐ |
| リフレクション有効（データなし） | 30-40秒 | 15-20回 | ❌ |

## 推奨設定

### 開発/テスト環境
```bash
ENABLE_REFLECTION=false
TOP_K=3
```

### 本番環境（データあり）
```bash
ENABLE_REFLECTION=true
TOP_K=3
# データベースに十分なデータを投入済み
```

## 追加の最適化案

1. **キャッシュ実装**: 同じクエリの結果をキャッシュ
2. **並列処理**: FTSとVector検索を並列実行（実装済み）
3. **インデックス最適化**: PostgreSQLのインデックス調整
4. **バッチ処理**: 複数の埋め込みを一度に生成

## テストコマンド

```bash
# パフォーマンス測定
python -c "import time; from src.agents.rag_graph import execute_rag_query; start=time.time(); execute_rag_query('test'); print(f'Time: {time.time()-start:.2f}s')"
```