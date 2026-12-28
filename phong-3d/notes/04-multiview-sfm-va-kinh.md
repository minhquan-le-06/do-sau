# 04. Multi-View SfM (`join.py`), Xử Lý Kính (`glass.py`, `glass_train.py`) và Hướng Nâng Cấp

> Giải phẫu pipeline ghép nhiều ảnh cùng phòng trong [`phong-3d/phong_3d/join.py`](../phong_3d/phong_3d/join.py), bài toán gương/kính trong [`phong-3d/phong_3d/glass.py`](../phong_3d/phong_3d/glass.py) & [`phong-3d/phong_3d/glass_train.py`](../phong_3d/phong_3d/glass_train.py), cùng kết quả tối ưu Tiled RootSIFT Matching và hướng nâng cấp (XFeat, RGB-D-N Glass, DA3/Pi3).

---

## 1. Giải phẫu Pipeline Ghép Nhiều Ảnh (`phong_3d/join.py`)

Mục tiêu của `join.py`: từ nhiều ảnh chụp cùng một phòng (không biết máy ảnh đứng đâu), đặt toàn bộ máy ảnh vào **chung một hệ tọa độ 3D và chung một tỉ lệ kích thước**, nhờ đó chỉ cần đo 1 độ dài thật ở một ảnh là biết kích thước ở mọi ảnh khác (giảm sai số trên 16 phòng iPad từ **7.3% → 3.7%** với Metric3D Small, **4.9% → 3.2%** với Large).

Pipeline gồm 5 giai đoạn toán học chặt chẽ:

1. **Trích xuất đặc trưng RootSIFT (`View.prepare`)**:
   - Đưa ảnh xám về cạnh dài `SIDE = 1200`, trích tối đa **6000 điểm đặc trưng SIFT** (`contrastThreshold=0.01`).
   - Biến đổi **RootSIFT** (Arandjelović & Zisserman 2012): chuẩn hóa L1 rồi lấy căn bậc hai:
     $$\tilde{d}_i = \sqrt{\frac{d_i}{\|d_i\|_1 + 10^{-9}}}$$
     Nhờ phép biến đổi này, tích vô hướng $\tilde{d}_i \cdot \tilde{d}_j$ tương đương trực tiếp với **Hellinger kernel** (đo độ giống phân phối tốt hơn Euclidean trên SIFT thô), và khoảng cách Euclidean đơn giản là $\sqrt{\max(2 - 2\,\tilde{d}_i\cdot\tilde{d}_j,\, 0)}$.
   - Gắn thêm mặt nạ `calm = ~geometry.edges(z)` để bỏ qua các điểm nằm ngay mép vật (nơi độ sâu dễ lẫn giữa tiền cảnh và hậu cảnh).

2. **So khớp hai chiều + Lowe Ratio Test (`shared`)**:
   - Giữ cặp $(i, j)$ nếu khoảng cách gần nhất nhỏ hơn $0.8\times$ khoảng cách gần nhì (`first < 0.8 * second`) **và** hai điểm là láng giềng tốt nhất của nhau (`mutual best`).

3. **Ước lượng tư thế tương đối bằng SQPnP + RANSAC + Kiểm tra thuận–nghịch (`stand` & `connect`)**:
   - Chiếu điểm 2D của ảnh 1 thành điểm 3D $P_1 = \text{ray}_1 \cdot Z_1$.
   - Giải bài toán PnP (3D $\to$ 2D trên ảnh 2) bằng `cv2.solvePnPRansac(..., flags=cv2.SOLVEPNP_SQPNP, iterationsCount=3000, confidence=0.9999)` với ngưỡng chiếu lại `8 * PIXEL * unit / focal`.
   - Tính tỉ lệ kích thước giữa hai phòng `size = median(Z_2 / q_z)` và lọc inliers đồng thuận cả vị trí 2D lẫn tỉ lệ độ sâu ($|\log(\text{ratio}/\text{size})| < 0.25$, cần $\ge 25$ điểm và $\ge 25\%$ tổng số cặp khớp).
   - **Kiểm tra nhất quán hai chiều (`connect`)**: chạy cả chiều $i \to j$ (`there`) và $j \to i$ (`back`); chỉ chấp nhận cạnh nối nếu phép quay hợp thành $R_{j\to i} R_{i\to j}$ lệch dưới **$8^\circ$**!

4. **Khởi tạo toàn cục bằng Cây Khung Cực Đại Kruskal (`chain` & `place`)**:
   - Sắp xếp các cặp ảnh theo số điểm khớp giảm dần, dùng Disjoint-Set (Union-Find) xây dựng **Kruskal Maximum Spanning Tree (MST)**.
   - Mỗi thành phần liên thông (có $\ge 2$ ảnh) là một cụm độc lập; chọn ảnh có tổng số khớp cao nhất làm gốc $(I, \vec{0}, 1.0)$ rồi lan truyền phép quay, tịnh tiến và tỉ lệ $(R, t, k)$ dọc theo các cạnh MST.

5. **Sparse Bundle Adjustment (`adjust`)**:
   - Biến tối ưu cho $n$ camera và $m$ điểm chung (tối đa `MOST = 150` điểm/cặp):
     - Mỗi camera: 7 tham số `[rotvec(3), translation(3), log_scale(1)]` $\Rightarrow 7n$ biến.
     - Mỗi điểm chung: 1 biến $\log Z_a$ (chiều sâu dọc tia ảnh $a$) $\Rightarrow m$ biến.
   - Hàm phần dư gồm: sai số chiếu lại 2D (`meet`), sai số nhất quán log-depth với cả hai ảnh (`depths`), qua hàm nén **Pseudo-Huber** để chống ngoại lai, cộng các ràng buộc cố định gốc tọa độ camera 0 và trung bình log-scale bằng 0.
   - Khai báo ma trận thưa Jacobian (`lil_matrix` $\to$ CSR) rồi giải bằng `scipy.optimize.least_squares(..., tr_solver="lsmr", max_nfev=60)`.

---

## 2. Tối Ưu A/B 3: Tiled RootSIFT Matching trong `join.py`

### Vấn đề bộ nhớ của bản gốc
Dòng gốc `likeness = one.looks @ other.looks.T` với `6000 × 6000` điểm đặc trưng `float32`:
- Ma trận `likeness` tốn **144 MB**, sau đó `np.argpartition(-likeness, 1, axis=1)` tạo thêm bản sao âm `-likeness` (**+144 MB**) và mảng chỉ số `int64` (**+288 MB**) $\Rightarrow$ tổng đột biến RAM lên tới **+553.6 MB** chỉ cho một phép so khớp!

### Giải pháp Tiled / Chunked Matching (đã tích hợp vào [`join.py`](../phong_3d/join.py))
Chia `one.looks` thành từng khối `chunk` hàng (mặc định `chunk=256`), nhân `block = one.looks[start:end] @ other.looks.T` (chỉ **6.1 MB**), đồng thời cập nhật chạy:
- `best0`, `val0`, `val1` theo từng hàng;
- `col_max`, `col_argmax` theo từng cột (dùng điều kiện chặt `blk_max > col_max` để giữ nguyên quy tắc phá hòa của `argmax(0)`).

### Kết quả đo thực tế (`n = 6000 × 6000`, trích từ [`results-ab.json`](../results-ab.json))

| Cấu hình | Bit-exact? | Thời gian (ms) | Tăng tốc | RSS trước (MB) | Peak RSS (MB) | Peak Delta RAM (MB) | Giảm RAM |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dense (cũ)** | tham chiếu | 2496.6 | 1.00× | 131.6 | 685.2 | **+553.57** | 1.0× |
| **Tiled `chunk=256` (mặc định mới)** | **100% khớp** | **261.4** | **9.55×** | 131.8 | **165.6** | **+33.72** | **16.4×** |
| **Tiled `chunk=512`** | **100% khớp** | **233.4** | **10.70×** | 132.0 | 201.4 | +69.39 | 8.0× |
| Tiled `chunk=1024` | 100% khớp | 710.2 | 3.52× | 131.7 | 271.3 | +139.65 | 4.0× |

**Tại sao Tiled không chỉ giảm RAM 16.4× mà còn NHANH HƠN ~10×?**
Khi khối `256 × 6000` (`6.1 MB`) nằm gọn trong **L3 Cache** của CPU Xeon thay vì liên tục cấp phát/giải phóng hàng trăm MB từ hệ điều hành (gây page fault + cache thrashing khi `argpartition` và `argmax(0)` quét toàn mảng 144 MB), băng thông bộ nhớ hiệu dụng tăng vọt! Kết quả được xác minh **bit-for-bit giống hệt** và vượt qua toàn bộ `phong-3d/tests/test_better.py` + `test_ab_bench.py`.

---

## 3. Giải Phẫu Xử Lý Kính (`glass.py` & `glass_train.py`)

### 3.1. Dựng lại tấm kính phẳng từ khung viền (`glass.py`)
Các mô hình độ sâu thường nhìn xuyên qua cửa kính/gương (Metric3D Small nhìn xuyên **57%** số điểm trên kính). Tuy nhiên, **khung cửa kính** thì mô hình thấy đúng!
- Với mỗi vùng kính liên thông (`area >= 0.1%` ảnh), `glass.pane()` lấy dải viền rộng `RIM = 1.2%` chiều rộng ảnh xung quanh kính.
- Điểm thông minh: thay vì khớp mặt phẳng trong không gian $(X, Y, Z)$, `glass.pane()` khớp mặt phẳng trong không gian **nghịch đảo độ sâu** $1/Z$ theo tọa độ ảnh $(v, u)$:
  $$\frac{1}{Z(v, u)} = \alpha \cdot \frac{v}{H} + \beta \cdot \frac{u}{W} + \gamma$$
  (Trong phép chiếu phối cảnh pinhole, mọi mặt phẳng 3D $n_x X + n_y Y + n_z Z = d$ đều thỏa chính xác phương trình tuyến tính của $1/Z$ theo $(u, v)$ — **không cần biết tiêu cự $f$!**)
- Chạy 200 vòng RANSAC với điểm ưu tiên mặt phẳng **gần hơn** (`score = on.mean() + 0.5 * behind.mean()`), rồi thay thế độ sâu bên trong mặt nạ kính ở những điểm mà tấm kính gần hơn độ sâu xuyên thấu (`near > 1/z`).

### 3.2. Mạng nhận diện kính nhẹ (`glass_train.py`)
Thay vì CLIPSeg nặng và tìm kính kém (như ghi trong `README.md`), [`glass_train.py`](../phong_3d/glass_train.py) huấn luyện mạng segmentation gọn dựa trên **MobileNetV4-Conv-Medium** (`timm`, Apache 2.0) + FPN decoder 96 kênh + Global Context pooling, xuất ONNX 1/4 độ phân giải, học từ dữ liệu tổng hợp `LayeredDepth-Syn` (BSD 3-Clause, lấy mặt nạ kính từ chênh lệch giữa lớp độ sâu đầu `depth_1` và lớp cuối `depth_8`) kết hợp `GSD` / `GSD-S`.

---

## 4. Hướng Nâng Cấp Tiếp Theo (Research Roadmap)

1. **Thay SIFT bằng XFeat (CVPR 2024)**:
   - SIFT trên CPU mất ~300–500 ms/ảnh `1200px` và yếu trên tường sơn trơn ít vân. **XFeat** (CNN siêu nhẹ ~2.5 MB, chạy ONNX CPU ~20–40 ms) trích xuất đặc trưng học sâu chịu thay đổi góc nhìn/ánh sáng tốt hơn nhiều trong phòng ít họa tiết.
2. **RGB-D-N Glass Segmentation**:
   - Hiện `glass_train.py` mới đưa **3 kênh RGB** vào MobileNetV4. Bổ sung thêm độ sâu `predicted_depth` và pháp tuyến `predicted_normal` từ Metric3D (dấu hiệu đặc trưng của kính: pháp tuyến nhảy bất thường hoặc độ sâu tụt sâu bất ngờ bên trong khung hình chữ nhật) sẽ giảm mạnh báo động giả trên tranh treo tường/TV.
3. **Feed-forward Multi-view Foundation Models (DA3 / Pi3 / Map-Anything)**:
   - Thay vì SfM cổ điển (SIFT $\to$ PnP $\to$ MST $\to$ BA) dễ đứt gãy thành nhiều cụm rời khi các góc chụp ít chồng lấn (chỉ ghép được 111/136 ảnh iPad), các mô hình đa góc nhìn thế hệ mới như **Depth Anything 3 (`da3-large --together`)** và **Pi3** nhận trực tiếp toàn bộ tập ảnh một phòng và dự đoán đồng thời camera pose + pointmap nhất quán trong một lượt forward (đã được chuẩn bị sẵn script chạy GPU Kaggle trong `phong-3d/kernel/others.py`).
