# Bài tập Buổi 8: AI hoạt động như thế nào? Từ hệ chuyên gia đến học máy và học sâu

## 1. Thảo luận

**Câu 1. Khi nào nên dùng hệ chuyên gia thay vì học máy?**
- Tri thức rõ ràng, ổn định, viết được thành luật NẾU–THÌ (tính thuế, chẩn đoán lỗi thiết bị).
- Có ít dữ liệu hoặc không có dữ liệu gán nhãn.
- Bắt buộc giải thích được lý do ra kết luận (y tế, pháp lý, tài chính).
- Phạm vi hẹp, luật ít thay đổi, cần kiểm soát chặt hành vi.

Nên chọn học máy khi quy luật quá phức tạp để viết tay nhưng có nhiều dữ liệu, hoặc tri thức thay đổi liên tục.

**Câu 2. Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?**
- Mạng có hàng triệu đến hàng tỷ trọng số; ít dữ liệu thì dễ quá khớp.
- Học sâu tự học đặc trưng từ dữ liệu thô (ảnh, âm thanh, văn bản), cần nhiều ví dụ đa dạng.
- Huấn luyện lặp nhiều epoch lan truyền tới/ngược, bản chất là nhân ma trận khối lượng lớn, cần GPU/TPU tính song song.

## 2. Hoạt động: phân loại Iris bằng k-NN và MLP

Chạy: `python code/iris_knn_mlp.py` (cần numpy, scikit-learn). Kết quả đầy đủ: `code/ket_qua.txt`.

Chia train/test 70/30, `random_state=42`, tập test 45 mẫu.

| Mô hình | Accuracy test | Số mẫu sai | Kiểm tra chéo 5 phần |
|---|---|---|---|
| k-NN (k=5) | **0,978** (44/45) | 1 virginica → versicolor | 0,960 ± 0,025 |
| MLP (16, 8) | **0,956** (43/45) | 2 virginica → versicolor | 0,960 ± 0,039 |

Ảnh hưởng của k (k-NN): k=1: 0,933; k=3: 0,956; **k=5: 0,978**; k=7, 9, 15: 0,956.

Nhận xét:
- Setosa luôn đúng 100%; chỉ nhầm giữa virginica và versicolor vì số đo gần nhau.
- Trên tập test k-NN hơn MLP 1 mẫu, nhưng kiểm tra chéo cho cả hai 0,96: tương đương nhau.
- Dữ liệu nhỏ (150 mẫu, 4 đặc trưng) thì mô hình đơn giản đã đủ tốt; phức tạp hơn không mặc nhiên tốt hơn.
- k quá nhỏ làm mô hình nhạy nhiễu.

## 3. Khác biệt giữa ba phương pháp

| Tiêu chí | Hệ chuyên gia | Học máy | Học sâu |
|---|---|---|---|
| Nguồn tri thức | Luật do chuyên gia viết | Tự rút quy luật từ dữ liệu | Mạng nơ-ron nhiều lớp, tự học đặc trưng |
| Dữ liệu cần | Ít | Vừa phải, thường có nhãn | Rất nhiều |
| Giải thích | Rõ ràng | Trung bình | Khó |
| Cập nhật | Sửa luật thủ công | Huấn luyện lại | Huấn luyện lại, cần GPU |
| Phù hợp | Luật ổn định, phạm vi hẹp | Dữ liệu bảng | Ảnh, tiếng nói, ngôn ngữ |

Học sâu ⊂ học máy ⊂ AI. Hệ chuyên gia cũng là AI nhưng không học từ dữ liệu.

## 4. Kiến trúc cơ bản của mạng nơ-ron

- **Nơ-ron:** y = f(w₁x₁ + … + wₙxₙ + b); x đầu vào, w trọng số, b độ lệch, f hàm kích hoạt.
- **Hàm kích hoạt** (sigmoid, ReLU, softmax) tạo tính phi tuyến; không có nó, nhiều lớp chỉ bằng một phép tuyến tính.
- **Các lớp:** đầu vào (4 số đo Iris) → lớp ẩn (16 và 8 nơ-ron) → đầu ra (xác suất 3 loài).
- **Huấn luyện:** lan truyền tới → tính mất mát (MSE/entropy chéo) → lan truyền ngược → cập nhật w ← w − η·∇L, lặp nhiều epoch.
- **Ví dụ XOR:** không tách được bằng đường thẳng, mạng 1 lớp ẩn giải được (dự đoán [0,02; 0,98; 0,98; 0,03]).
