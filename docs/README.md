# Documentation Index

XYZ System Helpdesk Agent のドキュメント一覧

## 📐 Architecture (アーキテクチャ)

システム設計と技術仕様に関するドキュメント

- [**GRAPH_ARCHITECTURE.md**](architecture/GRAPH_ARCHITECTURE.md)
  - LangGraphノードとエッジの関係図（Mermaid形式）
  - データベースルーティングフロー
  - 重み付きRRF融合の詳細

- [**TECHNICAL_DOCUMENTATION.md**](architecture/TECHNICAL_DOCUMENTATION.md)
  - システム全体の技術仕様
  - コンポーネント詳細
  - API仕様

- [**PLANNING_AND_REFLECTION_LOGIC.md**](architecture/PLANNING_AND_REFLECTION_LOGIC.md)
  - 検索計画立案ロジック
  - リフレクション機能の詳細
  - プロンプトエンジニアリング

## 🛠️ Development (開発)

開発者向けのガイドとコマンド集

- [**PROJECT_SUMMARY.md**](development/PROJECT_SUMMARY.md)
  - プロジェクト概要
  - 主要機能一覧
  - 技術スタック

- [**LESSONS_LEARNED.md**](development/LESSONS_LEARNED.md)
  - 開発中の学びと知見
  - トラブルシューティング事例
  - ベストプラクティス

- [**TEST_COMMANDS.md**](development/TEST_COMMANDS.md)
  - テスト実行コマンド一覧
  - 単体テスト・統合テスト
  - カバレッジ測定

- [**VERIFICATION_COMMANDS.md**](development/VERIFICATION_COMMANDS.md)
  - 動作確認コマンド集
  - デバッグ方法
  - パフォーマンス測定

## 🚀 Operations (運用)

セットアップと運用に関するガイド

- [**QUICK_START.md**](operations/QUICK_START.md)
  - クイックスタートガイド
  - 初期セットアップ手順
  - 基本的な使い方

- [**START_HERE.md**](operations/START_HERE.md)
  - はじめに読むドキュメント
  - システム要件
  - 環境構築

- [**PERFORMANCE_OPTIMIZATION.md**](operations/PERFORMANCE_OPTIMIZATION.md)
  - パフォーマンス最適化ガイド
  - インデックス調整
  - キャッシュ設定

- [**PERFORMANCE_FIX.md**](operations/PERFORMANCE_FIX.md)
  - パフォーマンス問題の修正方法
  - トラブルシューティング
  - 緊急対応手順

## 📦 Archive (アーカイブ)

過去のドキュメント（参考用）

- [CLEAN_OUTPUT_COMPLETE.md](archive/CLEAN_OUTPUT_COMPLETE.md) - 出力クリーン化の完了報告
- [FINAL_STATUS.md](archive/FINAL_STATUS.md) - 最終ステータス報告
- [PROGRESS_DISPLAY.md](archive/PROGRESS_DISPLAY.md) - 進捗表示の実装記録

## 🔗 関連リンク

- [プロジェクトREADME](../README.md) - プロジェクトのメインREADME
- [CLAUDE.md](../CLAUDE.md) - Claude Code用の仕様書
- [GitHub Repository](https://github.com/uchi736/customer-agent) - ソースコード

## 📝 ドキュメント規約

### ファイル命名規則
- アーキテクチャ: `COMPONENT_ARCHITECTURE.md`
- ガイド: `ACTION_GUIDE.md`
- リファレンス: `TOPIC_REFERENCE.md`

### 更新ルール
1. 新機能追加時は対応するドキュメントを更新
2. 破壊的変更時は移行ガイドを作成
3. アーカイブは3ヶ月以上更新のないドキュメント

## 最終更新: 2025-08-11