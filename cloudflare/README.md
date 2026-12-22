# 乃木フェス ポイント調整ツール Cloudflare検証版

Render本番（main）のPython/Flask版と独立して検証するためのWorker。
静的アセット（HTML/CSS/JavaScript）はCloudflare WorkersのStatic Assetsから
直接配信する。計算はブラウザ側で実行し、Workerはアクセスカウンターのみに使用する。

## Cloudflare設定
- GitHub: `tatsuyaqwer/nogifes-point-web`
- Worker名: `nogifes-point-web`
- ブランチ: `cloudflare-test`（Cloudflare側でこのブランチを選ぶ）
- ルートディレクトリ: リポジトリのルート
- ビルドコマンド: 空欄
- デプロイコマンド: `npx wrangler deploy`
- プレビュー: 当面無効（Durable Objectの初回マイグレーションを通常デプロイで実行）
- Freeプランを利用。wrangler.jsonc にSQLite Durable Objectの初回作成を定義済み。

## カウンター
- ページを新規読み込みすると1回加算、再計算や静的ファイルには加算しない。
- アクセス数であり、ユニークユーザー数ではない。
- 本日: 日本時間00:00で切替、累計: 永続保存。
- 同時アクセスの加算は単一SQL文で原子的に実行する。
- テスト版は0から独立集計し、過去のRender版の不安定な数字は合算しない。
- `GET /api/counter` で加算なしで確認、通常のページ読み込みは `POST /api/counter/visit`。
- 保存に失敗した場合、誤った0を表示せず、取得失敗と表示する。計算機能は利用可能。

## 検証
リポジトリルートで実行:
```
python cloudflare/tests/compare.py
node --test cloudflare/tests/counter.test.mjs
```
Node.js 22.13以降（node:sqlite対応）、Python 3.10以降。
1〜4枠の探索順、ランク表示、ポイント表、最大20候補を既存Python版と比較する。
カウンターのローカルテストでは、実際のSQLiteに同時200件加算、再オープン、
JST日付変更、参照/更新の分離、異なるオリジンからの更新拒否を確認する。
Cloudflareの本番ランタイム・無料枠・放置後の応答・実際の画面についてはデプロイ後に別途検証する。
