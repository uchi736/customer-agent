# 計画とリフレクションの詳細ロジックとプロンプト

## 1. 計画（Planning）ノード

### 概要
ユーザーの質問を分析し、最適な検索戦略を立案するノード。

### 実装場所
`src/agents/nodes.py` - `plan_search()` メソッド（178-232行目）

### プロンプト詳細

```python
system: "You are a search planning assistant. Analyze the user's question and create a search plan."

user: """Question: {query}

Create a search plan with:
1. Key search terms (Japanese and English if applicable)
2. Search strategy (hybrid/fts/vector)
3. 3-5 step plan

Format:
KEYWORDS: [list keywords]
STRATEGY: [hybrid/fts/vector]
STEPS:
1. [step 1]
2. [step 2]
..."""
```

### ロジックフロー

1. **入力分析**
   - ユーザーの質問を受け取る
   - 質問の意図を理解

2. **戦略決定**
   - `hybrid`: FTSとベクトル検索の両方を使用（デフォルト）
   - `fts`: キーワードベースの全文検索のみ
   - `vector`: 意味的類似性検索のみ

3. **出力パース**
   ```python
   # キーワード抽出
   KEYWORDS: パスワード, リセット, 忘れた, password, reset
   
   # 戦略選択
   STRATEGY: hybrid
   
   # 実行計画
   STEPS:
   1. パスワードリセット手順を検索
   2. ログイン問題のトラブルシューティングを確認
   3. 関連するセキュリティ設定を調査
   ```

4. **エラーハンドリング**
   - 最大3回のリトライ（`@with_retry`デコレータ）
   - 指数バックオフで再試行

## 2. リフレクション（Reflection）ノード

### 概要
生成された回答の品質を評価し、必要に応じて改善を行うノード。

### 実装場所
- `check_reflection()` - 400-421行目: リフレクションの必要性判定
- `reflect_and_improve()` - 423-469行目: 改善案の生成

### リフレクション判定ロジック

```python
def check_reflection(self, state: RAGState) -> Dict[str, Any]:
    # リフレクション有効チェック
    if not enable_reflection:
        return {"should_reflect": False}
    
    # 条件判定
    if reflection_count < 3:  # 最大3回まで
        if confidence_score < 0.7:  # 信頼度が低い
            should_reflect = True
        elif len(citations) == 0:  # 引用がない
            should_reflect = True
```

### リフレクションプロンプト

```python
system: "You are a quality checker. Analyze the answer and suggest improvements."

user: """Question: {query}
Answer: {answer}
Confidence: {confidence}

Identify issues and suggest improvements:
1. Is the answer complete?
2. Are citations appropriate?
3. What additional information is needed?

Provide specific improvement suggestions."""
```

### リフレクション実行フロー

1. **品質評価**
   - 回答の完全性チェック
   - 引用の適切性確認
   - 信頼度スコアの評価

2. **改善判定基準**
   - 信頼度 < 0.7: 回答の質が不十分
   - 引用数 = 0: 根拠が不明確
   - リフレクション回数 < 3: 改善の余地あり

3. **改善プロセス**
   ```
   初回生成 → 評価 → 改善案生成 → 再検索 → 再生成
                ↑                          ↓
                └──────── 最大3回 ─────────┘
   ```

## 3. 回答生成ロジック

### 信頼度スコア計算

```python
confidence_score = min(0.9, sum(doc.metadata.get("score", 0.5) 
                   for doc in search_results) / len(search_results))
```

- 各文書のスコアの平均値
- 最大値は0.9に制限（過信を防ぐ）
- デフォルトスコアは0.5

### 回答生成プロンプト

```python
system: """You are a helpful assistant answering questions based on provided context.
Answer in Japanese. Be concise and accurate.
If the context doesn't contain relevant information, say so."""

user: """Context:
{context}

Question: {query}

Answer:"""
```

## 4. 実行例

### 入力
```
質問: パスワードを忘れた
```

### 計画フェーズの出力
```
KEYWORDS: パスワード, 忘れた, リセット, ログイン, password, reset
STRATEGY: hybrid
STEPS:
1. パスワードリセット手順をマニュアルから検索
2. 関連するQAペアを確認
3. トラブルシューティング情報を収集
```

### リフレクション1回目
```
問題点:
- 回答が一般的すぎる
- 具体的な手順が不明確
- システム固有の情報が不足

改善案:
- XYZシステム固有の手順を追加
- メール認証の詳細を説明
- 所要時間の目安を提供
```

### リフレクション2回目
```
問題点:
- セキュリティ注意事項が不足

改善案:
- パスワード要件を明記
- 二要素認証の設定を推奨
```

### 最終回答
```
ログイン画面の「パスワードを忘れた方」リンクをクリックし、
登録済みのメールアドレスを入力してください。
パスワードリセット用のリンクがメールで送信されます。
メール内のリンクから新しいパスワードを設定してください。

パスワードは8文字以上で、英大文字・小文字・数字を含む必要があります。
```

## 5. パフォーマンス最適化

### 並列実行
- FTS検索とベクトル検索は並列実行可能
- LangGraphが自動的に並列化

### キャッシュ戦略
- 同一クエリの結果をセッション内でキャッシュ
- 埋め込みベクトルのキャッシュ

### 早期終了
- 高信頼度（>0.9）で即座に終了
- 十分な引用（3件）で終了

## 6. カスタマイズポイント

### 信頼度閾値の調整
```python
# src/agents/nodes.py - line 415
if answer.confidence_score < 0.7:  # この値を調整
```

### リフレクション回数の変更
```python
# src/agents/nodes.py - line 413
if answer and reflection_count < 3:  # この値を調整
```

### プロンプトのカスタマイズ
各プロンプトは業務要件に応じて調整可能：
- より詳細な回答が必要: プロンプトに具体性を追加
- 簡潔な回答が必要: 文字数制限を追加

## 7. トラブルシューティング

### リフレクションループが長い
- `ENABLE_REFLECTION=false`で一時的に無効化
- 信頼度閾値を下げる（0.7→0.5）

### 計画が不適切
- プロンプトに具体例を追加
- Few-shot学習用の例を提供

### 回答品質が低い
- コンテキストの量を増やす（TOP_K=3→5）
- リフレクション閾値を上げる（0.7→0.8）