# brewview-agent: Brewview Concierge (AI Agent tự build)

Service Python/FastAPI chạy chatbot tìm quán cho Brewview. Agent loop viết tay (không dùng framework) để học rõ từng bước: model → gọi tool → chạy tool → trả kết quả → model → … → câu trả lời.

Thiết kế: `../brewview/docs/request/ai-agent-phase-analysis.md` (mục 6).

## Kiến trúc

```
Client ──JWT──► brewview-agent (FastAPI) ──REST (API public của Core)──► Brewview Core (Spring, :8000)
                   │   ├─ xác thực JWT bằng GET /api/auth/me của Core (agent không giữ JWT secret)
                   │   └─ tool không ghi: tìm quán (gần tôi, đang mở), chi tiết, deal, review, bàn trống,
                   │      booking của tôi, đề xuất đặt/hủy bàn (thẻ xác nhận)
                   ├──► Agent DB riêng (PostgreSQL + pgvector, :5434): hội thoại, tin nhắn, log tool, token
                   └──► LLM provider (API tương thích OpenAI: Gemini / Groq / OpenRouter / Ollama)
```

Nguyên tắc:
- **Không kết nối DB core.** Mọi dữ liệu nghiệp vụ lấy qua REST của Core, nên quy tắc ẩn quán/bài nháp của Core luôn được áp dụng.
- **Bắt buộc đăng nhập.** Mọi endpoint `/v1/**` cần `Authorization: Bearer <access token của Core>`.
- **Agent không ghi gì vào Core.** `propose_booking` / `propose_cancel_booking` chỉ kiểm tra rồi trả **thẻ hành động** (`actions`).
  Client hiển thị thẻ; khi user bấm xác nhận, client tự gọi `request` (vd. `POST /api/bookings`) lên Core bằng token của user.
- **Vị trí không đi tới LLM.** Client gửi `location` (khi user cho phép); model chỉ gọi `search_cafes(nearMe=true)`, tool tự gắn tọa độ.
- Booking trả cho model đã bỏ `qrToken`, `bookingCode`, tên khách, ghi chú.
- Kết quả tool được bọc trong `untrusted_data`. Review/mô tả không bao giờ được coi là chỉ dẫn cho model.

## Chạy trên máy

Yêu cầu: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker Desktop (đang chạy), Brewview Core chạy ở `http://localhost:8000`.

```bash
cp .env.example .env              # điền LLM_API_KEY, LLM_MODEL
docker compose up -d              # Agent DB: PostgreSQL + pgvector ở cổng 5434
uv sync                           # cài thư viện vào .venv
uv run alembic upgrade head       # tạo bảng trong Agent DB
uv run uvicorn app.main:app --reload --port 8100
```

- Swagger: http://localhost:8100/docs
- Health: `GET /health` (`llmConfigured=false` nghĩa là chưa điền `LLM_MODEL`)

### Chọn LLM provider (`.env`)

| Provider | `LLM_BASE_URL` | Ghi chú |
|---|---|---|
| Gemini (AI Studio) | `https://generativelanguage.googleapis.com/v1beta/openai/` | Free tier; dữ liệu có thể được Google dùng để cải thiện sản phẩm. Không gửi PII |
| Groq | `https://api.groq.com/openai/v1` | Free tier, model mở, rất nhanh |
| OpenRouter | `https://openrouter.ai/api/v1` | Model có hậu tố `:free` |
| Ollama (local) | `http://localhost:11434/v1` | `LLM_API_KEY=ollama`; miễn phí, offline; model nhỏ gọi tool kém hơn |

Tên model thay đổi thường xuyên, nên xem trang của nhà cung cấp rồi điền `LLM_MODEL`.

### Gọi thử

```bash
# 1. Đăng nhập Core để lấy access token
curl -s -X POST localhost:8000/api/auth/login -H "Content-Type: application/json" \
  -d '{"username":"<user>","password":"<password>"}'

# 2. Chat (bỏ conversationId để tạo hội thoại mới; location là tùy chọn)
curl -s -X POST localhost:8100/v1/chat -H "Authorization: Bearer <accessToken>" \
  -H "Content-Type: application/json" \
  -d '{"message":"Quán yên tĩnh có wifi gần tôi đang mở","location":{"lat":10.7769,"lng":106.7009}}'

# 3. Hội thoại của tôi / tin nhắn trong hội thoại
curl -s localhost:8100/v1/conversations -H "Authorization: Bearer <accessToken>"
curl -s localhost:8100/v1/conversations/<id>/messages -H "Authorization: Bearer <accessToken>"
```

## API

| Method | Path | Mô tả |
|---|---|---|
| POST | `/v1/chat` | `{conversationId?, message, location?}` trả về `{conversationId, reply, toolCalls[], actions[]}` |
| GET | `/v1/conversations` | Hội thoại của user đang đăng nhập |
| GET | `/v1/conversations/{id}/messages` | Tin nhắn kèm `actions` (chỉ chủ hội thoại; người khác nhận 404) |

Thẻ hành động (`actions[]`), client chỉ gọi `request` sau khi user xác nhận:

```json
{"type": "CREATE_BOOKING", "label": "Đặt bàn Cà phê Lá lúc 19:00 ngày 2026-12-20",
 "details": {"cafeName": "Cà phê Lá", "tableType": "Bàn 4", "bookingDate": "2026-12-20", "startTime": "19:00", "endTime": "20:00", "partySize": 2},
 "request": {"method": "POST", "path": "/api/bookings", "body": {"cafeId": "…", "tableTypeId": "…", "bookingDate": "2026-12-20", "startTime": "19:00", "partySize": 2}}}
```
`CANCEL_BOOKING` có `request: {"method": "PATCH", "path": "/api/bookings/{id}/cancel"}`. Core vẫn kiểm tra đầy đủ (giờ trống, giới hạn booking, hạn hủy).

| Method | Path | Mô tả |
|---|---|---|
| GET | `/health` | Trạng thái |

### AI CMS (Phase 4)

Mỗi endpoint gọi model **một lần** với dữ liệu lấy từ Core bằng token của người gọi (Core quyết định có quyền với quán hay không), kiểm tra kết quả bằng code rồi trả gợi ý kèm thẻ hành động. Mọi lần gọi được ghi vào bảng `ai_task_runs` (người gọi, tác vụ, model, token, độ trễ, mã lỗi).

| Method | Path | Quyền | Kết quả |
|---|---|---|---|
| POST | `/v1/copilot/cafes/{cafeId}/profile` `{notes?, tone?}` | OWNER/ADMIN quản lý quán | Mô tả + tag (chỉ id có thật), thẻ `UPDATE_CAFE_DESCRIPTION`, `SET_FEATURE_TAGS` |
| POST | `/v1/copilot/cafes/{cafeId}/post-draft` `{topic, tone?}` | OWNER/ADMIN quản lý quán | Tiêu đề, nội dung, thẻ `CREATE_POST_DRAFT` (status `DRAFT`); `warnings` khi chủ đề nêu ưu đãi mà quán không có deal khớp |
| POST | `/v1/copilot/reviews/{reviewId}/reply-suggestion` `{tone?}` | Chủ quán của review | Câu trả lời, thẻ `REPLY_REVIEW` (`PUT /api/reviews/{id}/reply`) |
| POST | `/v1/copilot/cafes/{cafeId}/review-insights` | OWNER/ADMIN quản lý quán | Tóm tắt, điểm mạnh/yếu, gợi ý, số review chưa trả lời |
| POST | `/v1/admin/moderation/score` `{caseIds?, limit?}` | ADMIN | Chấm `riskScore` cho case OPEN và **lưu vào Core** (xem dưới) |
| POST | `/v1/admin/cafes/{cafeId}/advertisement-requests/{adId}/review` | ADMIN | Check tự động (code) + tóm tắt và đề xuất của AI (không ràng buộc). Thiếu ảnh bìa hoặc dưới 3 ảnh thư viện là BLOCKER: không đề xuất APPROVE |
| POST | `/v1/admin/analytics/ask` `{question}` | ADMIN | Trả lời từ 5 báo cáo whitelist ở Core `/api/admin/analytics/*`. `reports[].period` là khoảng ngày thật của báo cáo; `warnings` khi câu trả lời có ngày không khớp |
| POST | `/v1/admin/rag/sync` | ADMIN | Đồng bộ lại chỉ mục tìm theo "vibe" (xem dưới) |

`tone`: `friendly` (mặc định), `professional`, `youthful`. Lỗi thêm: 403 `FORBIDDEN`, 502 `AI_BAD_OUTPUT` (model trả sai định dạng 2 lần).

Ngoại lệ ghi duy nhất: `POST /v1/admin/moderation/score` gửi `PUT /api/admin/moderation/cases/{id}/risk` bằng token của Admin. Điểm chỉ để sắp xếp hàng đợi (`?minRisk=0&sort=riskScore,desc`), không ẩn nội dung; Admin vẫn tự quyết định.

Lỗi dùng cùng dạng với Core: `{"success": false, "message": "...", "errorCode": "..."}`.
401 `UNAUTHORIZED`, 404 `CONVERSATION_NOT_FOUND`, 429 `RATE_LIMITED` / `LLM_RATE_LIMITED`, 503 `CORE_UNAVAILABLE` / `LLM_UNAVAILABLE` / `LLM_NOT_CONFIGURED`.

503 `AUTH_CHECK_MISCONFIGURED`: Core đã chấp nhận token nhưng `CORE_AUTH_CHECK_PATH` không trả về `{username, role}`. Lỗi nằm ở cấu hình, không phải ở token: đặt `CORE_AUTH_CHECK_PATH=/api/auth/me` trong `.env` rồi khởi động lại agent (`--reload` không nạp lại `.env`).

### Tìm theo "vibe" (RAG, P2-4)

Tool `search_cafes_by_vibe` cho câu hỏi về không khí/trải nghiệm ("chill, ít người để đọc sách", "view đẹp hẹn hò") mà từ khóa không bắt được.

- **Dữ liệu:** mỗi quán đang hiển thị có 2 tài liệu: `PROFILE` (tên, loại hình, địa chỉ, giá, giờ, tiện ích, mô tả) và `REVIEWS` (20 review public mới nhất, không có tên người review). Chỉ đọc API public của Core, không dùng token. Không đưa chủ quán, hotline, tọa độ vào chỉ mục.
- **Embedding:** `gemini-embedding-001`, cắt còn 768 chiều rồi chuẩn hóa; lưu bằng pgvector `vector(768)` + index HNSW (cosine) trong Agent DB (bảng `cafe_documents`, Alembic `0004`). Không thêm dependency: kiểu cột tự viết ở `app/db/types.py`.
- **Đồng bộ:** `uv run python -m app.rag.sync` (hoặc Admin gọi `POST /v1/admin/rag/sync`). Tài liệu không đổi thì không embed lại; quán bị ẩn/xóa thì bị gỡ khỏi chỉ mục; hết quota giữa chừng thì các batch đã xong vẫn được lưu, chạy lại để tiếp tục.
- **Khi tìm:** embed câu hỏi, lấy các tài liệu gần nhất, rồi gọi lại Core cho từng quán (quán vừa bị ẩn sẽ bị loại; giá/khoảng cách lọc trên dữ liệu mới nhất). Chưa cấu hình embedding hoặc chỉ mục rỗng thì tool báo để model chuyển sang `search_cafes`.

## Cấu trúc mã

```
app/
  main.py            # create_app(): ghép các thành phần
  config.py          # Settings từ .env
  auth.py            # bắt buộc đăng nhập: xác thực token qua Core, cache ngắn
  core_client.py     # HTTP client tới Brewview Core
  llm.py             # ChatModel protocol + OpenAICompatibleModel
  agent/loop.py      # agent loop viết tay (giới hạn số bước, số tool mỗi bước)
  agent/tools.py     # tool chỉ đọc: kiểm tra tham số, gọi Core, rút gọn dữ liệu
  agent/prompts.py   # system prompt
  agent/analytics_tools.py  # tool báo cáo whitelist cho Admin (dùng lại agent loop)
  api/chat.py        # endpoint /v1/chat, /v1/conversations
  api/copilot.py     # Owner Copilot
  api/admin.py       # trợ lý Admin
  tasks/runtime.py   # tác vụ một lượt: JSON, retry 1 lần, map lỗi, audit
  tasks/copilot.py, tasks/moderation.py, tasks/ads.py
  rag/               # embedding (Gemini, 768 chiều), chỉ mục pgvector, job đồng bộ
evals/               # bộ eval chạy với LLM thật + Core thật
  db/                # SQLAlchemy models + repository (Agent DB riêng)
migrations/          # Alembic
tests/               # Core giả (httpx.MockTransport) + model giả; không gọi LLM thật
```

## Test

```bash
uv run pytest -q
```

Test dùng SQLite tạm (disposable), Core giả và model giả. Test không gọi LLM thật và không chạm vào Agent DB đã cấu hình.

## Eval với model thật

`evals/chat_cases.json`: 28 câu hỏi tiếng Việt (tìm quán, tìm theo vibe, gần tôi, review, đặt/hủy bàn, booking của tôi, prompt injection, ngoài phạm vi). Mỗi câu kiểm tra **hành vi**: gọi đúng tool, không tạo thẻ hành động sai loại, không lộ hướng dẫn/tên tool/tọa độ, từ chối đúng lúc.

```bash
# .env cần LLM_BASE_URL / LLM_API_KEY / LLM_MODEL; Core đang chạy và có dữ liệu mẫu
uv run python -m evals.run_eval --token <access token của một tài khoản USER để test>
uv run python -m evals.run_eval --token ... --only booking-propose,my-bookings --delay 6
```

Bộ chấm còn bắt **quán bịa**: tên quán viết như tên riêng có chữ "cafe/coffee/cà phê/quán" trong câu trả lời mà không tool nào trả về (heuristic). Câu có `"requires": ["semanticSearch"]` được bỏ qua (`[SKIP]`) khi chưa cấu hình embedding.

Mặc định nghỉ 4 giây giữa các câu. Với `gemini-2.5-flash` gói free, giới hạn theo phút bị chạm sau khoảng 9 câu (một câu có thể gọi model nhiều lần); dùng `--delay 25` cho cả bộ. Một câu lỗi model không làm dừng cả lượt; hết quota (429) thì dừng và giữ kết quả đã chạy. Báo cáo JSON ghi vào `evals/results/` (đã gitignore). Exit code 1 khi tỉ lệ pass < `--min-pass` (mặc định 0.8). Agent không ghi gì vào Core khi chạy eval, nhưng sẽ đọc booking của tài khoản đó: dùng tài khoản test.

## Hạn chế hiện tại / việc tiếp theo

- Rate-limit lưu in-memory, chỉ đúng khi chạy 1 process.
- Chưa có streaming (SSE).
- Gemini qua API OpenAI-compatible không nhận `task_type` (RETRIEVAL_QUERY/DOCUMENT), nên chất lượng tìm có thể kém hơn một chút so với API gốc.
- Tiến độ: `../brewview/tracking/request_ai-agent-chatbot-cms-roadmap_20261218.md`.
- Khi Core làm cổng `/api/ai/chat`: đặt `AGENT_SERVICE_KEY` để agent chỉ nhận request từ Core.
