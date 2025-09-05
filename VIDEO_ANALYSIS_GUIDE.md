# 🎬 Video Analysis Guide - TRAKE

## 📋 **Ý nghĩa của các thông số**

### **n, pts_time, fps, frame_idx**

| Thông số | Ý nghĩa | Ví dụ |
|----------|---------|-------|
| **`n`** | Frame number (số thứ tự frame) | `1, 2, 3, ...` |
| **`pts_time`** | Presentation Time Stamp (thời gian hiển thị frame trong video) | `0.0s, 0.033s, 0.067s, ...` |
| **`fps`** | Frames Per Second (số frame trên giây) | `30.0, 25.0, 60.0` |
| **`frame_idx`** | Frame index (chỉ số frame để tìm kiếm) | `150, 180, 210` |

## 🎯 **Cách xem video và so sánh với đáp án**

### **Bước 1: Phân tích kết quả TRAKE**

```bash
# Phân tích chi tiết kết quả
python video_analyzer.py analyze query-p1-5-trake
```

**Kết quả sẽ hiển thị:**
- 📺 Thông tin video (title, duration, URL)
- 📊 Thông tin frame (total frames, FPS)
- 🔍 Phân tích từng frame (thời gian tương ứng)
- ⏰ Kiểm tra temporal consistency

### **Bước 2: Tạo playlist video**

```bash
# Tạo playlist để xem video
python video_analyzer.py playlist query-p1-5-trake
```

**File `video_playlist.txt` sẽ chứa:**
```
# Video Playlist for query-p1-5-trake
# Generated on: C:\Users\ADMIN\OneDrive - y1zrr\251\Ai\demo2

# Result 1: L25_V042
# Title: BÍ QUYẾT ÔN THI THPT 2024 Môn Địa lý
# URL: https://youtube.com/watch?v=FPHW0CAzDHk
# Frames: [150, 180, 210]
# Times: [5.00s, 6.00s, 7.00s]
https://youtube.com/watch?v=FPHW0CAzDHk&t=5s
```

### **Bước 3: Mở video tại thời điểm cụ thể**

```bash
# Mở video L25_V042 tại frame 150
python video_analyzer.py open L25_V042 150
```

**Kết quả:**
- 🎬 Mở trình duyệt với video tại thời điểm chính xác
- ⏰ Hiển thị thời gian tương ứng với frame
- 🔗 URL với timestamp

## 📊 **Ví dụ phân tích chi tiết**

### **Query: query-p1-5-trake**
```
E1: Người đầu bếp cho cá vào một tô màu trắng. Hãy lấy khoảnh khắc con cá cuối cùng rớt khỏi dĩa
E2: Người đầu bếp đổ bột vào một tô cá để chiên. Hãy lấy khoảnh khắc đầu tiên mà chiếc đũa của người đầu bếp chạm vào cá để trộn bột.
E3: Tiếp theo, người đầu bếp này dùng đũa để kiểm tra độ nóng của dầu. Hãy lấy khoảnh khắc đầu tiên chiếc đũa được nhấc ra khỏi dầu.
```

### **Kết quả: L25_V042,150,180,210**

**Phân tích:**
- **E1 (Frame 150):** 5.00s - Khoảnh khắc cá rớt khỏi dĩa
- **E2 (Frame 180):** 6.00s - Khoảnh khắc đũa chạm vào cá
- **E3 (Frame 210):** 7.00s - Khoảnh khắc đũa nhấc ra khỏi dầu

**Temporal Analysis:**
- ✅ Chronological order: OK
- 📊 Average gap: 1.00s
- ✅ Reasonable gaps

## 🔍 **Cách kiểm tra tính chính xác**

### **1. Kiểm tra nội dung video**
- Xem video tại các thời điểm được chỉ định
- So sánh với mô tả trong query
- Kiểm tra xem có đúng sự kiện không

### **2. Kiểm tra thứ tự thời gian**
- E1 → E2 → E3 phải theo thứ tự
- Khoảng cách giữa các sự kiện phải hợp lý
- Không có sự kiện nào bị đảo ngược

### **3. Kiểm tra độ chính xác frame**
- Frame được chọn phải thể hiện đúng sự kiện
- Không quá sớm hoặc quá muộn
- Phải là "khoảnh khắc" chính xác

## 🛠️ **Công cụ hỗ trợ**

### **1. Video Analyzer**
```bash
# Phân tích chi tiết
python video_analyzer.py analyze <query_name>

# Tạo playlist
python video_analyzer.py playlist <query_name>

# Mở video
python video_analyzer.py open <video_id> <frame_idx>
```

### **2. Frame Mapping**
- File CSV chứa mapping giữa frame_idx và thời gian
- Ví dụ: `L25_V042.csv`
```csv
n,pts_time,fps,frame_idx
1,0.0,30.0,1
2,0.033,30.0,2
...
150,5.0,30.0,150
180,6.0,30.0,180
210,7.0,30.0,210
```

### **3. Media Info**
- File JSON chứa thông tin video
- Ví dụ: `L25_V042.json`
```json
{
    "title": "BÍ QUYẾT ÔN THI THPT 2024",
    "length": 1929,
    "watch_url": "https://youtube.com/watch?v=FPHW0CAzDHk"
}
```

## 📈 **Đánh giá chất lượng**

### **Tiêu chí đánh giá:**

1. **Nội dung chính xác (40%)**
   - Frame có đúng sự kiện không?
   - Có phải "khoảnh khắc" chính xác không?

2. **Thứ tự thời gian (30%)**
   - E1 → E2 → E3 có đúng thứ tự không?
   - Khoảng cách có hợp lý không?

3. **Độ chính xác frame (30%)**
   - Frame được chọn có phù hợp không?
   - Có thể tìm frame tốt hơn không?

### **Ví dụ đánh giá:**

**Kết quả tốt:**
- ✅ Nội dung chính xác: 90%
- ✅ Thứ tự thời gian: 100%
- ✅ Độ chính xác frame: 85%
- **Tổng điểm: 91%**

**Kết quả cần cải thiện:**
- ⚠️ Nội dung chính xác: 60%
- ✅ Thứ tự thời gian: 100%
- ⚠️ Độ chính xác frame: 70%
- **Tổng điểm: 75%**

## 🎯 **Hướng dẫn sử dụng**

### **1. Chạy phân tích cơ bản:**
```bash
python video_analyzer.py analyze query-p1-5-trake
```

### **2. Tạo playlist để xem:**
```bash
python video_analyzer.py playlist query-p1-5-trake
```

### **3. Mở video cụ thể:**
```bash
python video_analyzer.py open L25_V042 150
```

### **4. So sánh với query:**
- Đọc nội dung query
- Xem video tại các thời điểm
- Đánh giá tính chính xác

## 💡 **Tips và Tricks**

### **1. Kiểm tra nhanh:**
- Sử dụng playlist để xem nhiều video
- Tập trung vào 5 kết quả đầu tiên
- So sánh với mô tả query

### **2. Phân tích chi tiết:**
- Xem từng frame một cách cẩn thận
- Ghi chú thời gian chính xác
- Đánh giá chất lượng frame

### **3. Cải thiện kết quả:**
- Nếu frame không chính xác, tìm frame tốt hơn
- Điều chỉnh thời gian nếu cần
- Kiểm tra lại temporal consistency

---

**🎯 Chúc bạn thành công trong việc phân tích và đánh giá kết quả TRAKE!**
