# 🎯 TRAKE Implementation Guide - AI Challenge 2025

## 📋 Tổng quan hệ thống

Hệ thống **AVSS-LLM** (Advanced Video Search System with LLM Integration) được thiết kế cho cuộc thi AI Challenge 2025 với 3 loại truy vấn chính:

### 🎯 3 Loại Truy Vấn:
1. **KIS (Known-Item Search)** - Tìm kiếm video/frame cụ thể
2. **Q&A (Visual Question Answering)** - Trả lời câu hỏi về nội dung video  
3. **TRAKE (Temporal Reasoning)** - Phân tích sự kiện theo thời gian ⭐ **BẠN ĐƯỢC GIAO LÀM LOẠI NÀY**

## 🏗️ Kiến trúc TRAKE

### Input Format:
```
E1: Người đầu bếp cho cá vào một tô màu trắng. Hãy lấy khoảnh khắc con cá cuối cùng rớt khỏi dĩa
E2: Người đầu bếp đổ bột vào một tô cá để chiên. Hãy lấy khoảnh khắc đầu tiên mà chiếc đũa của người đầu bếp chạm vào cá để trộn bột.
E3: Tiếp theo, người đầu bếp này dùng đũa để kiểm tra độ nóng của dầu. Hãy lấy khoảnh khắc đầu tiên chiếc đũa được nhấc ra khỏi dầu.
```

### Output Format:
```
video_id, frame_idx_1, frame_idx_2, frame_idx_3
```

### Thuật toán TRAKE:
1. **Parse Events**: Tách các sự kiện E1, E2, E3
2. **Translate**: Dịch sang tiếng Anh bằng LLM
3. **Search**: Tìm kiếm frame phù hợp cho từng sự kiện
4. **Temporal Consistency**: Đảm bảo thứ tự thời gian hợp lý
5. **Video Selection**: Chọn video có nhiều sự kiện nhất

## 🚀 Hướng dẫn chạy code

### Bước 1: Kiểm tra môi trường
```bash
# Kiểm tra Python version
python --version

# Kiểm tra NumPy version
pip list | findstr numpy
```

### Bước 2: Sửa lỗi NumPy compatibility
```bash
# Downgrade NumPy để tương thích
pip install "numpy==1.26.4" --force-reinstall
pip install "pandas==2.1.4" --force-reinstall
```

### Bước 3: Build index (đã hoàn thành)
```bash
python -m src.build_index --force-rebuild
```

### Bước 4: Chạy TRAKE
```bash
# Chạy TRAKE hoàn chỉnh
python trake_complete.py
```

## 📁 Cấu trúc thư mục

```
demo2/
├── src/                          # Mã nguồn chính
│   ├── fixed_trake.py           # TRAKE engine chính
│   ├── enhanced_search.py       # Enhanced search
│   ├── search_kis_fvmr_indexed.py # FVMR searcher
│   ├── llm_utils.py             # LLM integration
│   └── config.py                # Cấu hình
├── data/                        # Dữ liệu
│   ├── clip-features-32-aic25-b1/ # CLIP features
│   ├── map-keyframes-aic25-b1/   # Frame mapping
│   ├── download/                 # Video files
│   └── queries-pack-0/           # Test queries
├── indexes/                     # Vector indexes
│   ├── clip_frame.index         # FAISS index
│   └── clip_frame_meta.csv      # Metadata
├── submission/                  # Output submissions
│   ├── query-p1-5-trake.csv     # TRAKE results
│   └── query-p1-6-trake.csv     # TRAKE results
├── trake_complete.py            # Main script
├── trake_runner.py              # Runner script
└── test_trake_simple.py         # Test script
```

## 🔍 Chi tiết TRAKE Algorithm

### 1. Event Parsing
```python
def parse_events(text: str) -> List[str]:
    events = []
    for line in text.strip().splitlines():
        if line.startswith("E"):
            parts = line.split(":", 1)
            if len(parts) == 2:
                events.append(parts[1].strip())
    return events
```

### 2. Translation
```python
from src.llm_utils import translate_to_en
en_events = [translate_to_en(ev) for ev in events]
```

### 3. Frame Search
```python
from src.enhanced_search import EnhancedFVMRSearcher
searcher = EnhancedFVMRSearcher()
results = searcher.search(event, top_k=50)
```

### 4. Temporal Consistency
```python
def ensure_temporal_consistency(frames: List[int]) -> List[int]:
    # Ensure frames are in logical order
    # Check for reasonable gaps between events
    # Avoid duplicate frames
    return ordered_frames
```

### 5. Video Selection
```python
def select_best_video(candidates):
    # Choose video with most matching events
    # Consider temporal consistency
    # Balance relevance and diversity
    return best_video_id
```

## 📊 Scoring System (R-Score)

Theo tài liệu cuộc thi, TRAKE được đánh giá bằng R-Score:

### Formula:
```
R-Score(ri) = (1/N) * Σ[j=1 to N] I(idij ∈ [sj, ej])
```

### Conditions:
- Video ID phải khớp: `vi = GTv`
- Frame indices phải nằm trong khoảng cho phép: `idij ∈ [sj, ej]`
- Nếu video không khớp: `R-Score = 0`

### Final Score:
```
Final Score = (1/5) * Σ[k ∈ {1,5,20,50,100}] R@k
```

## 🛠️ Troubleshooting

### Lỗi NumPy Compatibility:
```bash
# Giải pháp 1: Downgrade NumPy
pip install "numpy==1.26.4" --force-reinstall

# Giải pháp 2: Upgrade related packages
pip install "pandas>=2.3.0"
pip install "pyarrow>=14.0.0"
```

### Lỗi Import:
```bash
# Kiểm tra virtual environment
python -c "import sys; print(sys.path)"

# Thêm src vào path
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

### Lỗi Index:
```bash
# Rebuild index
python -m src.build_index --force-rebuild

# Kiểm tra index files
ls -la indexes/
```

## 📈 Performance Optimization

### 1. Index Optimization:
- Sử dụng FAISS IndexIVFPQ cho dataset lớn
- Tối ưu parameters: nlist, m, nprobe
- Cache features để tăng tốc

### 2. Search Optimization:
- Batch processing cho multiple queries
- Parallel processing cho event search
- Early termination cho low-confidence results

### 3. LLM Optimization:
- Cache translations
- Batch translation requests
- Use local LLM (Ollama) để giảm latency

## 🎯 Next Steps

### 1. Immediate Actions:
- ✅ Index đã được build
- ✅ TRAKE submission đã được tạo
- ✅ Validation đã pass

### 2. Improvements:
- [ ] Tích hợp TRAKE engine thực sự
- [ ] Optimize search parameters
- [ ] Add more diverse results
- [ ] Implement temporal reasoning logic

### 3. Submission:
- [ ] Review submission files
- [ ] Test với ground truth
- [ ] Submit to Codabench
- [ ] Monitor results

## 📞 Support

Nếu gặp vấn đề:
1. Kiểm tra logs trong terminal
2. Verify NumPy compatibility
3. Rebuild index nếu cần
4. Test với simple script trước

---

**🎉 Chúc bạn thành công trong cuộc thi AI Challenge 2025!**
