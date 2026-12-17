# News AI Agent

News AI Agent là trợ lý hỏi đáp về tin AI từ 22 nguồn RSS tiếng Việt và tiếng Anh, gồm VnExpress, GenK, TechCrunch, arXiv và Hugging Face. Với câu hỏi như “Hôm nay có tin gì mới về mô hình ngôn ngữ?”, ứng dụng tìm trong kho tin đã thu thập, đọc lại các bài liên quan rồi tạo câu trả lời kèm nguồn để người đọc đối chiếu.

## Từ bản tin RSS đến câu trả lời

| Bước | Cách xử lý |
| --- | --- |
| Thu thập | Đọc từng feed, tải trang bài viết và trích xuất nội dung bằng Trafilatura. Nếu không lấy được toàn văn, dùng phần tóm tắt trong RSS. |
| Chọn bài | Kiểm tra tiêu đề, nguồn, URL, thời điểm đăng và từ khóa AI. Mặc định chỉ giữ bài trong 48 giờ gần nhất có ít nhất 300 từ. URL được dùng để loại bài trùng. |
| Lập chỉ mục | Lưu bài vào bảng `articles` trong PostgreSQL. Chia văn bản thành các đoạn tối đa 500 ký tự với phần chồng lấn 50 ký tự, rồi lưu embedding của từng đoạn vào pgvector cùng ID bài gốc. |
| Truy xuất | Chuẩn hóa “hôm nay” theo giờ Việt Nam. Tìm tối đa 10 đoạn gần nhất cho câu hỏi gốc và cho mỗi biến thể truy vấn, gộp các ID trùng rồi đọc lại toàn văn từ PostgreSQL. |
| Trả lời | Gửi các bài tìm được cùng tiêu đề, nguồn, ngày đăng và URL cho mô hình. Prompt yêu cầu trả lời bằng ngôn ngữ của người hỏi, dẫn nguồn và nêu rõ khi thiếu thông tin. |

### Hai mô hình đảm nhiệm việc gì?

**Mô hình embedding** mặc định là `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Mô hình chạy trên CPU và chuyển cả đoạn tin lẫn câu truy vấn thành vector để tìm kiếm theo nghĩa. Văn bản dùng để tìm kiếm là từng đoạn ngắn, còn ngữ cảnh đưa vào câu trả lời là toàn bộ bài liên quan.

**Mô hình chat** được chọn bằng `MODEL_NAME` và gọi qua API tương thích OpenAI. Nó tham gia hai lần trong mỗi lượt hỏi. Lần đầu, nó tạo tối đa ba cách diễn đạt khác của câu hỏi, có thể bổ sung thuật ngữ tiếng Anh. Lần sau, nó tổng hợp kết quả từ các bài đã truy xuất. Mỗi lượt hiện chỉ dùng câu hỏi mới nhất, kể cả khi giao diện hiển thị nhiều tin nhắn trong cùng cuộc trò chuyện.

## Chạy dự án

Cần Python 3.12 trở lên, [uv](https://docs.astral.sh/uv/), một endpoint cho mô hình chat và PostgreSQL có extension `vector` (có thể dùng Supabase). Với database mới, chuẩn bị bảng bài viết trước khi nạp tin. Schema tối thiểu tương thích với mã lưu trữ là:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS articles (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    url text NOT NULL UNIQUE,
    title text NOT NULL,
    source text NOT NULL,
    content text NOT NULL,
    published_at timestamptz NOT NULL
);
```

Cài dependencies và tạo tệp cấu hình cục bộ bằng PowerShell:

```powershell
uv sync
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Điền các giá trị vào `.env` theo [.env.example](.env.example).

| Biến | Giá trị cần thiết |
| --- | --- |
| `OPEN_API_KEY`, `BASE_URL`, `MODEL_NAME` | Khóa, địa chỉ API gốc và tên model hoặc deployment của cùng một nhà cung cấp. Với Azure OpenAI v1, đường dẫn kết thúc ở `/openai/v1`. |
| `SUPABASE_DATABASE_URL`, `SUPABASE_COLLECTION_NAME` | Chuỗi kết nối PostgreSQL và tên collection chứa vector của dự án. |
| `LANGSMITH_PROJECT`, `LANGSMITH_API_KEY`, `LANGSMITH_TRACING` | Giữ các trường cấu hình theo tệp mẫu. Đặt tracing thành `true` và điền khóa thật khi muốn theo dõi lời gọi model trong LangSmith. |
| `INTERNAL_API_KEY` | Khóa gửi qua header `x-api-key` khi gọi các API quản lý dữ liệu trên bản phân phối này. |
| `DELETE_HOUR`, `EMBEDDING_MODEL` | Thay đổi thời gian giữ tin hoặc model embedding khi cần. |

Khởi chạy API:

```powershell
uv run uvicorn news_ai_agent.main:app --reload
```

Mở [giao diện hỏi đáp](http://localhost:8000) hoặc [tài liệu API](http://localhost:8000/docs). Lần khởi động đầu cần kết nối tới kho mô hình để tải embedding và tới PostgreSQL để khởi tạo kho vector.

### Nạp bài và thử một câu hỏi

Nếu kho tin còn trống, nạp một đợt nhỏ trước. Ví dụ dưới đây yêu cầu tối đa 5 bài **mỗi feed** trước khi lọc. Dùng giá trị `INTERNAL_API_KEY` đã cấu hình khi được hỏi.

```powershell
$newsKey = Read-Host 'Internal API key'
Invoke-RestMethod -Method Post -Uri 'http://localhost:8000/ingest?limit=5' -Headers @{ 'x-api-key' = $newsKey }

$question = @{ message = 'Gần đây có tin gì về mô hình ngôn ngữ?'; thread_id = 'demo' }
$answer = Invoke-RestMethod -Method Post -Uri 'http://localhost:8000/chat' -ContentType 'application/json; charset=utf-8' -Body ($question | ConvertTo-Json)
$answer.response
```

### Chạy API và cập nhật tin định kỳ bằng Docker

```powershell
docker compose up --build -d
```

Compose chạy hai dịch vụ. `agent-api` phục vụ giao diện và API ở cổng 8000. `data-worker` xóa bài quá hạn cùng embedding, đọc tối đa 20 bài mỗi feed rồi chờ một giờ trước lượt tiếp theo. Cả hai dùng PostgreSQL tại địa chỉ trong `.env`. Nếu đổi endpoint hoặc model, chạy lại `docker compose up -d` để các dịch vụ nhận cấu hình mới.

## API

| Phương thức | Đường dẫn | Chức năng |
| --- | --- | --- |
| GET | `/health` | Kiểm tra API đã khởi động xong. |
| POST | `/chat` | Trả lời câu hỏi và trả về tên model, thời gian xử lý cùng mã hội thoại. |
| POST | `/ingest?limit=5` | Thu thập, lọc và lưu bài. Giá trị `limit` hợp lệ từ 1 đến 1000 cho mỗi feed. |
| POST | `/refresh` | Xóa bài quá hạn và nạp tin mới. |
| POST | `/reset?confirm=RESET` | Xóa toàn bộ bài trong bảng `articles` và collection vector đã cấu hình. |

## Đọc mã nguồn và chạy kiểm thử

- [sources.py](src/news_ai_agent/sources.py) khai báo danh sách feed. [news_filter.py](src/news_ai_agent/news_filter.py) chứa tiêu chí lọc tin.
- [storage.py](src/news_ai_agent/storage.py) lưu toàn văn, tạo chỉ mục vector và xóa bài hết hạn.
- [retrieve.py](src/news_ai_agent/retrieve.py) mở rộng truy vấn và tìm bài. [agent.py](src/news_ai_agent/agent.py) ghép ngữ cảnh và gọi mô hình với các [prompt](src/news_ai_agent/prompts.py).
- [main.py](src/news_ai_agent/main.py) khai báo các route FastAPI và phục vụ [giao diện web](src/news_ai_agent/static/index.html).
- [tests/](tests/) kiểm tra bộ lọc và thao tác lưu, xóa bài, gồm cả trường hợp URL trùng và lỗi cơ sở dữ liệu. Chạy bằng `uv run pytest tests`.
