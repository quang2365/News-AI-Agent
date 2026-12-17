# News AI Agent

Ứng dụng thu thập tin công nghệ, lọc tin liên quan đến AI, lưu bài viết vào PostgreSQL/Supabase và lập chỉ mục vector bằng PGVector để phục vụ retrieval.

## Cài đặt

Yêu cầu Python 3.12 trở lên và [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
Copy-Item .env.example .env
# Điền các giá trị thật vào .env
```

Không đưa `.env` hoặc API key vào Git.

## Giao diện web

Khởi chạy API để mở giao diện trợ lý tin tức tại `http://localhost:8000`:

```powershell
uv run uvicorn news_ai_agent.main:app --reload
```

Giao diện hỗ trợ trò chuyện với kho tin tức và cập nhật bài viết từ các nguồn RSS. API vẫn có thể được sử dụng trực tiếp tại `/docs`.

## Hai luồng chính

Luồng nạp dữ liệu:

```text
RSS → tải nội dung bài viết → lọc tin AI → lưu bảng articles
    → chia chunk → tạo embedding → Supabase/PGVector
```

Chạy bằng:

```powershell
uv run news-ai-agent-ingest
```

Tham số `limit` của `collect_news(limit=20)` được áp dụng riêng cho từng RSS source. Với 8 nguồn trong `sources.py`, lần chạy có thể thu tối đa 20 bài mỗi nguồn trước khi qua bộ lọc.

Để xóa toàn bộ dữ liệu trong bảng `articles` và collection PGVector đang cấu hình:

```powershell
uv run news-ai-agent-reset --confirm RESET
```

Đây là thao tác không thể khôi phục từ ứng dụng; hãy kiểm tra `.env` trước khi chạy.

Luồng retrieval được cung cấp bởi `news_ai_agent.retrieve.answer(question)`. Hàm này tìm các chunk liên quan trong PGVector rồi gửi context cho DeepSeek qua giao diện OpenAI-compatible:

```python
from news_ai_agent.retrieve import answer

response = answer("AI mới nhất đang có xu hướng nào?")
print(response)
```

`uv run news-ai-agent` hiện là lệnh bảo trì dữ liệu: xóa các bài viết quá thời hạn `DELETE_HOUR` (mặc định 48 giờ), cùng embedding của chúng. Nó chưa phải CLI hỏi đáp tương tác.

## Cấu trúc mã nguồn

```text
.
├── data/sample_documents/       # Tài liệu mẫu, không tự động nạp
├── docs/architecture.md         # Mô tả kiến trúc
├── tests/                       # Unit tests cho filter và storage
├── src/news_ai_agent/
│   ├── sources.py               # RSS và trích xuất nội dung bài viết
│   ├── news_filter.py           # Lọc tin theo tuổi, độ dài, từ khóa, URL
│   ├── storage.py               # PostgreSQL articles và PGVector
│   ├── ingest.py                # Điều phối luồng nạp dữ liệu
│   ├── retrieve.py              # Vector retrieval và sinh câu trả lời
│   ├── model.py                 # Khai báo model/domain nếu cần
│   ├── monitoring.py            # Logger JSON và metrics trong bộ nhớ
│   ├── utils.py                 # Kết nối database dùng chung
│   ├── config.py                # Đọc biến môi trường
│   └── main.py                  # CLI bảo trì dữ liệu
├── .env.example
├── pyproject.toml
└── uv.lock
```

Các module được giữ ở package gốc để tránh tạo package con cho từng hàm nhỏ. Project vẫn dùng `src` layout để mã được cài đặt và import theo đúng package.

## Biến môi trường

Các biến bắt buộc gồm:

```text
DEEPSEEK_API_KEY
LANGSMITH_API_KEY
LANGSMITH_PROJECT
SUPABASE_DATABASE_URL
SUPABASE_COLLECTION_NAME
```

Biến thường dùng thêm:

```text
DEEPSEEK_BASE_URL=https://api.deepseek.com
PRIMARY_MODEL=deepseek-chat
LANGSMITH_TRACING=false
DELETE_HOUR=48
```

## Kiểm tra

```powershell
uv run pytest
```

Các bài test hiện có tập trung vào bộ lọc tin và thao tác xóa dữ liệu hết hạn. Việc chạy ingestion hoặc retrieval thật cần kết nối Supabase, model embedding và API key hợp lệ.
