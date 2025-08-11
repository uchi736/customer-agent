# 計画とリフレクション過程の表示機能

## 実装内容

インタラクティブモードで、RAGシステムの内部処理過程を可視化する機能を追加しました。

## 表示される情報

### 1. 計画フェーズ 📋
```
📋 Planning search strategy...
   • パスワードリセット方法を検索
   • ログイン関連のトラブルシューティング
```

### 2. 検索フェーズ 🔍
```
🔍 Searching documents...      # 全文検索
🧮 Finding similar content...   # ベクトル検索
✓ Found 3 relevant sources      # 検索結果の統合
```

### 3. 回答生成フェーズ 💭
```
💭 Generating answer...
```

### 4. リフレクションフェーズ 🔄
```
🔄 Improving answer quality...
   Reflection 1/3              # 1回目の改善
   Reflection 2/3              # 2回目の改善
```

## 表示例

```
You: パスワードを忘れた

━━━ Processing your query ━━━
📋 Planning search strategy...
   • パスワードリセット手順を検索
   • ログイン問題の解決方法を確認
🔍 Searching documents...
🧮 Finding similar content...
✓ Found 3 relevant sources
💭 Generating answer...
🔄 Improving answer quality...
   Reflection 1/3