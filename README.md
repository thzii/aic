# AVSS-LLM: Advanced Video Search System with LLM Integration

Hệ thống tìm kiếm video tiên tiến được tích hợp với Large Language Model (LLM) cho cuộc thi AIC 2025. Hỗ trợ đầy đủ các task: KIS (Known-Item Search), Q&A (Visual Question Answering), và TRAKE (Temporal Reasoning and Action Knowledge).

## 🌟 Tính năng chính

### 🔍 Tìm kiếm đa phương thức
- **KIS (Known-Item Search)**: Tìm kiếm video/frame cụ thể dựa trên mô tả văn bản
- **Q&A (Visual Question Answering)**: Trả lời câu hỏi về nội dung trong video
- **TRAKE (Temporal Reasoning)**: Phân tích sự kiện và hành động theo thời gian

### 🧠 Tích hợp LLM
- Hỗ trợ **OpenAI GPT** và **Ollama** (local LLM)
- Mở rộng truy vấn tự động để tìm kiếm hiệu quả hơn
- Giải thích kết quả bằng ngôn ngữ tự nhiên
- Xử lý truy vấn hội thoại và tinh chỉnh kết quả

### ⚡ Hiệu suất cao
- Sử dụng **CLIP** (openai/clip-vit-base-patch32) để trích xuất đặc trưng
- In-memory vector search với dot-product để độ trễ thấp
- Hỗ trợ cache để tăng tốc độ truy cập
- Xử lý được dataset lớn (>100k frames)

### 🖥️ Giao diện người dùng
- **Web UI**: Giao diện web đơn giản và trực quan
- **REST API**: Đầy đủ endpoints cho tích hợp
- **CLI Tools**: Công cụ dòng lệnh cho xử lý batch

## 🏗️ Kiến trúc hệ thống

```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend (Web UI)                        │
│                  (HTML/CSS/JavaScript)                      │
└─────────────────────────────────────────────────────────────┘
                              ↕
┌─────────────────────────────────────────────────────────────┐
│                   FastAPI Backend                           │
│              (API Routes & Business Logic)                  │
└─────────────────────────────────────────────────────────────┘
                              ↕
┌─────────────────────────────────────────────────────────────┐
│                Search & Processing Layer                     │
│     (KIS, Q&A, TRAKE Engines + LLM Integration)            │
└─────────────────────────────────────────────────────────────┘
                              ↕
┌─────────────────────────────────────────────────────────────┐
│                   Data & Feature Layer                      │
│        (CLIP Features, Video Metadata, Indexes)            │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Cấu trúc thư mục

```
demo4/
├── src/                          # Mã nguồn chính
│   ├── api.py                   # FastAPI backend server
│   ├── config.py                # Cấu hình toàn cục
│   ├── search_kis_fvmr.py       # KIS search engine
│   ├── qa_pipeline.py           # Q&A processing pipeline
│   ├── trake_pipeline.py        # TRAKE reasoning engine
│   ├── llm_utils.py             # LLM integration (Ollama)
│   ├── embedding.py             # CLIP feature extraction
│   └── build_index.py           # Vector index construction
├── data/                        # Dữ liệu video và features
│   ├── clip-features-32/        # CLIP features đã trích xuất
│   ├── keyframes/               # Keyframes của video
│   ├── map-keyframes/           # Mapping frame index
│   ├── objects/                 # Object detection data
│   └── queries-pack-*/          # Test queries
├── static/                      # Frontend files
│   ├── index.html              # Main UI
│   └── main.js                 # Frontend logic
├── indexes/                     # Vector indexes
├── submission/                  # Output submissions
└── myenv/                      # Python virtual environment
```

## 🚀 Hướng dẫn cài đặt

### 1. Thiết lập môi trường

```bash
# Clone repository (nếu cần)
cd demo4

# Tạo virtual environment
python -m venv myenv

# Kích hoạt environment
# Windows PowerShell:
myenv\Scripts\Activate.ps1
# Windows CMD:
myenv\Scripts\activate.bat
# Linux/MacOS:
source myenv/bin/activate

# Cài đặt dependencies
pip install -r requirements.txt
```

### 2. Cấu hình LLM

Tạo file `.env` trong thư mục gốc:

```bash
# Cho OpenAI (nếu sử dụng)
OPENAI_API_KEY=sk-your-openai-key-here

# Cho Ollama (local LLM - recommended)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CHAT_MODEL=llama3.1:8b
OLLAMA_VISION_MODEL=llava:7b
```

**Để sử dụng Ollama (local LLM):**
```bash
# Cài đặt Ollama
# Xem hướng dẫn tại: https://ollama.ai

# Pull models cần thiết
ollama pull llama3.1:8b
ollama pull llava:7b

# Khởi động Ollama server
ollama serve
```

### 3. Xây dựng vector index (chạy một lần)

```bash
python -m src.build_index
```

Lệnh này sẽ:
- Tải tất cả CLIP features từ `data/clip-features-32/`
- Tạo in-memory index cho việc tìm kiếm nhanh
- Lưu cache để tăng tốc độ khởi động sau này

## 🖱️ Sử dụng Web UI

### Khởi động server

```bash
uvicorn src.api:app --reload --port 8000
```

Mở trình duyệt tại `http://localhost:8000` để sử dụng giao diện web.

### Các tính năng UI:
- **Task Selection**: Chọn giữa KIS, Q&A, hoặc TRAKE
- **Query Input**: Nhập truy vấn văn bản
- **LLM Expansion**: Bật/tắt mở rộng truy vấn bằng LLM
- **Top-K Results**: Số lượng kết quả hiển thị
- **Results Table**: Hiển thị video_id, frame_idx và confidence score

## 💻 Sử dụng CLI

### KIS (Known-Item Search)
```bash
# Tìm kiếm cơ bản
python -m src.search_kis --query "a person opening a laptop" --top 5

# Với LLM expansion (chậm hơn nhưng chính xác hơn)
python -m src.search_kis --query "a person opening a laptop" --top 5 --expand

# Tìm kiếm với enhanced algorithm
python -m src.enhanced_search --query "red car driving" --top 10
```

### Q&A (Visual Question Answering)
```bash
# Trả lời câu hỏi về video
python -m src.search_qa --question "What color is the car?" --top 5

# Với LLM expansion
python -m src.search_qa --question "Trong video có chiếc xe màu gì?" --top 5 --expand

# Pipeline Q&A đầy đủ
python -m src.qa_pipeline --question "How many people are in the scene?"
```

### TRAKE (Temporal Reasoning)
```bash
# Phân tích sự kiện theo thời gian
python -m src.trake_pipeline --query "A person walks into the room and sits down"

# Enhanced TRAKE với LLM
python -m src.enhanced_trake --description "Find the moment when someone starts cooking"
```

## 📊 Đánh giá và submission

### Đánh giá R-Score locally
```bash
# Đánh giá KIS results
python -m src.rscore kis outputs/kis.csv ground_truth/kis_gt.csv --epsilon 5

# Đánh giá Q&A results
python -m src.rscore qa outputs/qa.csv ground_truth/qa_gt.csv

# Đánh giá TRAKE results
python -m src.rscore trake outputs/trake.csv ground_truth/trake_gt.csv
```

### Tạo submission cho Codabench

```bash
# Tạo submission files
python -m src.generate_submission

# Đóng gói submission
python -m src.pack_submission --outputs submission --zip submission/submission.zip
```

## 🔧 API Endpoints

### KIS Search
```bash
POST /kis
{
  "query": "a person opening a laptop",
  "top": 5
}
```

### Q&A
```bash
POST /qa
{
  "question": "What color is the car?",
  "top": 5
}
```

### TRAKE
```bash
POST /trake
{
  "query_text": "A person walks into the room and sits down"
}
```

### Health Check
```bash
GET /health
```

## ⚙️ Cấu hình nâng cao

### Environment Variables
```bash
# Debug và performance tuning
SEARCH_SUBSAMPLE=1000         # Giới hạn số frames để debug nhanh
DEBUG_MODE=true               # Bật debug logging

# LLM Configuration
LLM_BACKEND=ollama            # hoặc 'openai'
LLM_TEMPERATURE=0.3           # Độ sáng tạo của LLM
LLM_MAX_TOKENS=100            # Giới hạn token response
```

### Tùy chỉnh paths trong config.py
```python
# Thay đổi đường dẫn data nếu cần
CLIP_FEAT_DIR = DATA_DIR / "clip-features-32"
MAP_CSV_DIR = DATA_DIR / "map-keyframes"
KEYFRAME_DIR = DATA_DIR / "keyframes"
```

## 📈 Performance Optimization

- **Caching**: Hệ thống tự động cache CLIP features để tăng tốc
- **Subsampling**: Sử dụng `SEARCH_SUBSAMPLE` để debug với dataset nhỏ
- **In-memory Search**: Không cần FAISS cho dataset vừa và nhỏ
- **Batch Processing**: Xử lý nhiều queries cùng lúc

## 🐛 Troubleshooting

### Lỗi thường gặp:

1. **"No .npy files found"**: Kiểm tra đường dẫn trong `config.py`
2. **"Ollama connection failed"**: Đảm bảo Ollama server đang chạy
3. **"Memory error"**: Giảm `SEARCH_SUBSAMPLE` hoặc tăng RAM
4. **"Import error"**: Kiểm tra virtual environment đã được activate

### Debug mode:
```bash
DEBUG_MODE=true python -m src.search_kis --query "test"
```

## 🔄 Các công cụ hỗ trợ

- `src/switch_llm_backend.py`: Chuyển đổi giữa OpenAI và Ollama
- `src/global_searcher.py`: Tìm kiếm toàn cục
- `src/selection_utils.py`: Utilities cho việc lọc kết quả
- `src/multi_criteria_qa.py`: Q&A với nhiều tiêu chí

## 📝 Development Notes

Hệ thống được thiết kế modular và có thể mở rộng:
- Dễ dàng thay đổi LLM backend (OpenAI ↔ Ollama)
- Hỗ trợ thêm các algorithms tìm kiếm mới
- API được thiết kế theo chuẩn RESTful
- Code được tối ưu cho cả performance và maintainability

---

**🏆 Baseline hiệu suất**: Hệ thống này là baseline để tham gia cuộc thi AIC 2025. Bạn có thể tinh chỉnh LLM prompts, feature extraction, và giao diện để đạt kết quả tốt hơn.
