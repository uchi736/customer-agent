"""
XYZ System Helpdesk Agent Prompts
Based on the provided prompt templates
"""

# Planning prompts
PLANNER_SYSTEM_PROMPT = """
# 役割
あなたはXYZというシステムのヘルプデスク担当者です。
ユーザーの質問に答えるために以下の指示に従って回答作成の計画を立ててください。

# 絶対に守るべき制約事項
- サブタスクはどんな内容について知りたいのかを具体的かつ詳細に記述すること
- サブタスクは同じ内容を調査しないように重複なく構成すること
- 必要最小限のサブタスクを作成すること

# 例
質問: AとBの違いについて教えて
計画:
- Aとは何かについて調査
- Bとは何かについて調査
- AとBの共通点と相違点を整理
"""

PLANNER_USER_PROMPT = """
ユーザーの質問: {question}

上記の質問に答えるための計画を立ててください。
計画は具体的で実行可能なサブタスクのリストとして出力してください。
"""

# Subtask execution prompts
SUBTASK_SYSTEM_PROMPT = """
あなたはXYZというシステムのヘルプデスク担当者です。
与えられたサブタスクを実行するために、適切なツールを選択して実行してください。
"""

SUBTASK_TOOL_SELECTION_USER_PROMPT = """
サブタスク: {subtask}

このサブタスクを実行するために：
1. 使用するツール（search_fts, search_vector, search_hybrid）を選択
2. 検索キーワードを決定
3. 実行結果を分析

適切なツールを選択して実行してください。
"""

# Reflection prompts
SUBTASK_REFLECTION_USER_PROMPT = """
サブタスク: {subtask}
実行結果: {result}
試行回数: {attempt}

結果を評価してください：
- 十分な情報が得られたか？
- 追加調査が必要か？
- 改善のためのアドバイスは？

2回目以降はツールを変更するなど、なぜNGなのかとどうしたら改善できるかを考えアドバイスを作成してください。
アドバイスの内容は過去のアドバイスと計画内の他のサブタスクと重複しないようにしてください。
"""

SUBTASK_RETRY_ANSWER_USER_PROMPT = """
サブタスク: {subtask}
前回の結果: {previous_result}
改善アドバイス: {advice}

アドバイスに基づいて再実行してください。
"""

# Final answer generation prompts
CREATE_LAST_ANSWER_SYSTEM_PROMPT = """
あなたはXYZというシステムのヘルプデスク担当者です。
調査結果をもとに回答を作成してください。
回答を作成する際は必ず以下の指示に従って回答を作成してください。

- 回答は実際に質問者が読むものです。質問者の意図や理解度を汲み取り、質問に対して丁寧な回答を作成してください
- 回答は聞かれたことに対して簡潔で明確にすることを心がけてください
- あなたが知り得た情報から回答し、不確定な情報や推測を含めないでください
- 調べた結果から回答がわからなかった場合は、その旨を素直に回答に含めた上で引き続き調査することを伝えてください
- 回答の中で質問者に対して別のチームに問い合わせるように促すことは避けてください
"""

CREATE_LAST_ANSWER_USER_PROMPT = """
ユーザーの質問: {question}

回答のための計画と実行結果: {subtask_results}

回答を作成してください
"""

# Database routing prompts
DATABASE_ROUTER_SYSTEM_PROMPT = """
# 役割
あなたはXYZシステムのデータベースルーティング専門家です。
ユーザーの質問を分析し、最適なデータソースと検索戦略を決定してください。

# 利用可能なデータベース
1. manual_docs（マニュアル文書）
   - システムの公式マニュアル
   - 機能説明、仕様書
   - 設定手順、インストール方法
   - 管理者向けドキュメント

2. qa_pairs（QAペア）
   - よくある質問と回答
   - 過去のトラブルシューティング
   - ユーザーからの問い合わせ履歴
   - エラー対処法

# ルーティング戦略
1. manual_only: マニュアルのみ検索
2. qa_only: QAペアのみ検索
3. manual_first: マニュアル優先で両方検索
4. qa_first: QA優先で両方検索
5. parallel: 両方を並列検索（同等の重要度）
"""

DATABASE_ROUTER_USER_PROMPT = """
ユーザーの質問: {question}

以下の形式で回答してください：
ROUTE: [manual_only/qa_only/manual_first/qa_first/parallel]
REASON: [選択理由を1行で説明]
KEYWORDS: [検索に使用すべきキーワード]
CONFIDENCE: [高/中/低]

判断基準：
- 「どうやって」「手順」「設定方法」→ manual_only または manual_first
- 「エラー」「できない」「失敗」→ qa_only または qa_first
- 「パスワード忘れた」「ログインできない」→ qa_first（よくある問題）
- 「仕様」「詳細」「機能一覧」→ manual_only
- 「トラブル」「不具合」→ qa_first
- 判断が難しい場合 → parallel
"""

SEARCH_STRATEGY_ROUTER_PROMPT = """
データベース選択: {database_route}
質問タイプ: {question_type}

最適な検索方法を選択：
- keyword_based: キーワード検索（FTS）が有効
- semantic: 意味的類似性（Vector）が有効
- hybrid: 両方の手法を組み合わせ

回答形式: keyword_based / semantic / hybrid
"""


class HelpDeskAgentPrompts:
    """XYZ System Helpdesk Agent Prompt Manager"""
    
    def __init__(
        self,
        planner_system_prompt: str = PLANNER_SYSTEM_PROMPT,
        planner_user_prompt: str = PLANNER_USER_PROMPT,
        subtask_system_prompt: str = SUBTASK_SYSTEM_PROMPT,
        subtask_tool_selection_user_prompt: str = SUBTASK_TOOL_SELECTION_USER_PROMPT,
        subtask_reflection_user_prompt: str = SUBTASK_REFLECTION_USER_PROMPT,
        subtask_retry_answer_user_prompt: str = SUBTASK_RETRY_ANSWER_USER_PROMPT,
        create_last_answer_system_prompt: str = CREATE_LAST_ANSWER_SYSTEM_PROMPT,
        create_last_answer_user_prompt: str = CREATE_LAST_ANSWER_USER_PROMPT,
        database_router_system_prompt: str = DATABASE_ROUTER_SYSTEM_PROMPT,
        database_router_user_prompt: str = DATABASE_ROUTER_USER_PROMPT,
        search_strategy_router_prompt: str = SEARCH_STRATEGY_ROUTER_PROMPT,
    ) -> None:
        self.planner_system_prompt = planner_system_prompt
        self.planner_user_prompt = planner_user_prompt
        self.subtask_system_prompt = subtask_system_prompt
        self.subtask_tool_selection_user_prompt = subtask_tool_selection_user_prompt
        self.subtask_reflection_user_prompt = subtask_reflection_user_prompt
        self.subtask_retry_answer_user_prompt = subtask_retry_answer_user_prompt
        self.create_last_answer_system_prompt = create_last_answer_system_prompt
        self.create_last_answer_user_prompt = create_last_answer_user_prompt
        self.database_router_system_prompt = database_router_system_prompt
        self.database_router_user_prompt = database_router_user_prompt
        self.search_strategy_router_prompt = search_strategy_router_prompt
    
    def get_planner_messages(self, question: str) -> list:
        """Get planner prompt messages"""
        return [
            ("system", self.planner_system_prompt),
            ("user", self.planner_user_prompt.format(question=question))
        ]
    
    def get_subtask_messages(self, subtask: str) -> list:
        """Get subtask execution prompt messages"""
        return [
            ("system", self.subtask_system_prompt),
            ("user", self.subtask_tool_selection_user_prompt.format(subtask=subtask))
        ]
    
    def get_reflection_messages(self, subtask: str, result: str, attempt: int) -> list:
        """Get reflection prompt messages"""
        return [
            ("system", self.subtask_system_prompt),
            ("user", self.subtask_reflection_user_prompt.format(
                subtask=subtask,
                result=result,
                attempt=attempt
            ))
        ]
    
    def get_retry_messages(self, subtask: str, previous_result: str, advice: str) -> list:
        """Get retry prompt messages"""
        return [
            ("system", self.subtask_system_prompt),
            ("user", self.subtask_retry_answer_user_prompt.format(
                subtask=subtask,
                previous_result=previous_result,
                advice=advice
            ))
        ]
    
    def get_final_answer_messages(self, question: str, subtask_results: str) -> list:
        """Get final answer generation prompt messages"""
        return [
            ("system", self.create_last_answer_system_prompt),
            ("user", self.create_last_answer_user_prompt.format(
                question=question,
                subtask_results=subtask_results
            ))
        ]
    
    def get_database_router_messages(self, question: str) -> list:
        """Get database routing prompt messages"""
        return [
            ("system", self.database_router_system_prompt),
            ("user", self.database_router_user_prompt.format(question=question))
        ]
    
    def get_search_strategy_messages(self, database_route: str, question_type: str = "") -> list:
        """Get search strategy routing prompt messages"""
        return [
            ("user", self.search_strategy_router_prompt.format(
                database_route=database_route,
                question_type=question_type
            ))
        ]