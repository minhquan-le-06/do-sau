# 03. Metric3D v2, Hình Học Phòng 3D (`room.py`, `straight.py`) và Thí Nghiệm `predicted_normal`

> Giải phẫu toàn bộ pipeline đo phòng bằng mét trong [`do-sau/do_sau/metric.py`](../../do-sau/do_sau/metric.py), [`do-sau/do_sau/room.py`](../../do-sau/do_sau/room.py) và [`phong-3d/phong_3d/straight.py`](../phong_3d/straight.py), cùng kết quả đo thực tế A/B `predicted_normal` trong [`results-ab.json`](../results-ab.json).

---

## 1. Canonical Camera Space Transform & Bài Toán Lãng Phí 56% Padding

### 1.1. Tại sao đo mét từ 1 ảnh bị mơ hồ tiêu cự?
Một vật cao $1\text{ m}$ đứng cách máy $2\text{ m}$ qua ống kính tiêu cự $f$ có cùng kích thước ảnh với vật cao $1\text{ m}$ đứng cách $4\text{ m}$ qua ống kính $2f$. **Metric3D v2** giải quyết sự mơ hồ này bằng **Canonical Camera Space Transform**:
1. Trong lúc huấn luyện, mọi ảnh đều được đưa về một camera chuẩn cố định có tiêu cự chuẩn $f_{\text{canonical}} = \text{CANONICAL} = 1000\text{ px}$ và khung hình cố định `FRAME = (616, 1064)` ([`metric.py`](../../do-sau/do_sau/metric.py)).
2. Khi suy luận, ảnh đầu vào $(W_0, H_0)$ được thu phóng giữ tỉ lệ sao cho vừa khít khung `616 × 1064`, phần trống hai bên (hoặc trên dưới) được đệm bằng màu trung bình ImageNet `MEAN = (123.675, 116.28, 103.53)`.
3. Đầu ra $Z_{\text{canon}}$ của mạng tương ứng với $f = 1000\text{ px}$. Để đổi về độ sâu cho một ống kính có tiêu cự chuẩn hóa theo chiều cao ảnh $f_h$ (đơn vị: số lần chiều cao ảnh), `MetricModel.look()` và `build()` thực hiện:
   $$Z_{\text{raw}} = Z_{\text{canon}} \cdot \frac{H_{\text{active}}}{1000}, \qquad Z_{\text{metres}} = Z_{\text{raw}} \cdot f_h$$
   Ưu điểm thiết kế lớn trong `do-sau`: **đổi tiêu cự ống kính `focal` không bao giờ phải chạy lại mô hình ONNX**, chỉ cần nhân lại một hằng số vô hướng!

### 1.2. Cái giá phần cứng: 56.6% Padding Waste trên ảnh dọc `3:4`
Do `FRAME = (616, 1064)` có tỉ lệ cố định `1.73:1` (ngang rộng):
- Ảnh `16:9` (`1280×720`) khi fit vào `616×1064` có vùng ảnh thật `1064×599` $\Rightarrow$ chỉ lãng phí **2.8%** padding.
- Ảnh `4:3` (`1280×960`) có vùng thật `821×616` $\Rightarrow$ lãng phí **22.8%** padding.
- Ảnh `3:4` dọc (`960×1280`, kiểu chụp điện thoại phổ biến nhất!) có vùng thật chỉ **`462×616`** $\Rightarrow$ **56.6% diện tích tensor là padding rỗng!**

Số liệu đo thật trong [`results-hw.json`](../results-hw.json) xác nhận điều này:
- `metric3d-small` (`143.76 MiB`, `37.50M` params, Peak RSS **1582.1 MB**) mất gần như **y hệt nhau ~2.29–2.43 giây** cho cả 3 tỉ lệ (`3:4`: `2427.1 ms`, `4:3`: `2285.5 ms`, `16:9`: `2308.5 ms`), vì ViT phải tính Self-Attention trên toàn bộ khung `616×1064` bất kể hơn nửa khung hình là màu xám trống!
- Về phân rã toán tử (`4:3`): `FusedMatMul` (23.9%) + `MatMul` (21.2%) = **45.1%**, `Conv` + `FusedConv` = **21.1%**, `Transpose` = **9.7%**, `Resize` = **8.4%**.
- Về lượng tử hóa ([`results-quant.json`](../results-quant.json)): khác hẳn Depth Anything V2, **Metric3D v2 cực kỳ nhạy với PTQ INT8**! Ngay cả `dynamic_int8` (`72.93 MB`) cũng làm sai số tương đối nhảy lên **AbsRel = 102.6%** (Spearman tụt còn `0.816`), còn `static_int8_qdq` sập hoàn toàn (**AbsRel = 365.1%**, Spearman `0.181`). Lý do: mạng dự đoán giá trị mét tuyệt đối qua đầu giải mã lặp nhạy biên độ; sai lệch nhỏ ở kích hoạt ViT bị khuếch đại phi tuyến. Kết luận: **giữ FP32 (hoặc FP16/BF16 trên GPU) cho Metric3D v2**.

---

## 2. Giải phẫu Hình Học Phòng trong `room.py` và `straight.py`

### 2.1. Tìm mặt phẳng tường/sàn bằng RANSAC (`room.walls`)
Từ bản đồ độ sâu $Z(u, v)$ và tiêu cự $(f_x, f_y)$:
1. Chiếu ngược ra đám mây điểm 3D $P(u, v) = \big(\frac{u - c_x}{f_x} Z,\; \frac{v - c_y}{f_y} Z,\; Z\big)$ trong hệ tọa độ camera (phải, xuống, ra xa).
2. Loại bỏ các biên nhảy độ sâu bằng `edges(z, step=0.05, near=2)` (giãn nở/co hình thái học).
3. Tính pháp tuyến cục bộ `facing` bằng sai phân hữu hạn trên $P$ đã làm mờ `blur(7×7)` với bước `reach=6`: $\vec{n} = \Delta_x P \times \Delta_y P$.
4. Lặp tối đa `most=6` lần: lấy mẫu $\le 4000$ điểm, chạy 150 vòng RANSAC kiểm tra đồng phẳng $|(q - q_i)\cdot n_i| < 0.015 Z$ và đồng hướng $n\cdot n_i > 0.94$, tinh chỉnh mặt phẳng bằng PCA (`fit_plane` dùng trị riêng nhỏ nhất của ma trận hiệp phương sai), rồi lọc thành phần liên thông lớn nhất có diện tích $\ge 5\%$ ảnh.

### 2.2. Nắn thẳng phòng bằng góc vuông & Levenberg–Marquardt (`room.numbers` & `room.straighten`)
Mô hình độ sâu đơn ảnh thường làm phòng bị "nông" hoặc "sâu" quá mức (góc vuông tường–tường bị biến thành góc tù hoặc nhọn). `room.py` mô hình hóa phép hiệu chỉnh mượt toàn cục chỉ với **3 tham số** $x = (a, b, c)$:
$$\log Z'(u, v) = \log Z(u, v) + a \cdot \text{across}(u) + b \cdot \text{down}(v) + c \cdot \log\!\left(\frac{Z(u, v)}{\operatorname{median}(Z)}\right)$$
Các cặp mặt phẳng gần vuông góc ($|n_i \cdot n_j| < \sin 12^\circ$) hoặc gần song song ($\|n_i \times n_j\| < \sin 12^\circ$) được ép về vuông góc/song song chính xác bằng tối ưu **Levenberg–Marquardt với hàm mất mát Pseudo-Huber**:
$$\min_x \sum_k 2\left(\sqrt{1 + r_k(x)^2} - 1\right), \qquad r(x) = \left[\frac{\text{sai số góc}}{\text{radians}(1.5^\circ)},\; \frac{x}{\text{USUAL}}\right]$$
Trong thực tế, `USUAL = (1e-4, 1e-4, 0.06)` hầu như khóa $a, b \approx 0$ và chỉ cho phép **biến dạng lũy thừa (power-law bend)** $Z' \propto Z^{1 + c}$ hoạt động, giúp tránh overfit.

### 2.3. Nắn hình từ các đoạn đo thật (`straight.from_lengths`)
Khi người dùng nhập vài độ dài thật (1–5 đoạn), [`straight.py`](../phong_3d/straight.py) quét lưới 25 giá trị $c \in [-0.3, 0.3]$ (`BENDS`), tính tỉ lệ $r_i(c) = \hat{L}_i(c) / L_i^{\text{true}}$, và chọn $c^*$ cực tiểu hóa sai lệch log-scale cộng phạt chuẩn hóa Gaussian:
$$c^* = \arg\min_{c \in \text{BENDS}} \left(\frac{\sum_i |\log r_i(c) - \operatorname{median}_j \log r_j(c)|}{0.05} + \frac{1}{2}\left(\frac{c}{0.1}\right)^2\right)$$
Kết quả thực tế (đã đo trên 130 ảnh iPad trong `README.md`): kết hợp nắn góc vuông + 3 độ dài thật kéo sai số trung vị của bản Small từ **4.2% xuống 2.8%** (và bản Large xuống **2.3%**).

---

## 3. Thí Nghiệm A/B: Khai Thác `predicted_normal` của Metric3D v2 trong `room.py`

File ONNX `metric3d-v2-small-674a6650.onnx` vốn **xuất sẵn 3 đầu ra**: `predicted_depth`, `predicted_normal` `(1, 3, H, W)`, và `normal_confidence` `(1, H, W)`, nhưng `do_sau/metric.py` hiện chỉ đọc `predicted_depth` và bỏ qua `predicted_normal`.

Chúng ta đã mở rộng `room.walls(..., normals=None)` ([`room.py`](../../do-sau/do_sau/room.py)) để nhận trực tiếp pháp tuyến và chạy benchmark A/B ([`ab_bench.py`](../phong_3d/ab_bench.py), kết quả lưu tại [`results-ab.json`](../results-ab.json)).

### 3.1. Khả năng chống nhiễu trên phòng tổng hợp (nhiễu gợn sóng tương quan không gian $\sigma$)

| Nhiễu độ sâu $\sigma$ | FD: Số tường | FD: Độ phủ (%) | FD: Lỗi `up` (°) | FD: Thời gian (ms) | `pred_normal`: Số tường | `pred_normal`: Độ phủ (%) | `pred_normal`: Lỗi `up` (°) | `pred_normal`: Thời gian (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.000` | 4 | 94.15% | 0.005° | 114.5 | 4 | **100.00%** | **0.000°** | **93.3** |
| `0.005` | 4 | 87.91% | 0.040° | 131.9 | 4 | **99.64%** | **0.038°** | **91.9** |
| `0.010` | 4 | 51.44% | 0.121° | 127.5 | 4 | **89.63%** | **0.111°** | **113.1** |
| **`0.020`** | **0 (sập!)** | **0.00%** | **9.425°** | 53.8 | **3** | **42.54%** | **0.298°** | 96.6 |
| `0.040` | 0 | 0.00% | 9.425° | 51.9 | 0 | 0.00% | 9.425° | 36.3 |

**Phân tích**:
- Phép lấy đạo hàm sai phân hữu hạn (`FD`) **khuếch đại nhiễu tần số cao** của bản đồ độ sâu. Chỉ cần độ sâu gợn sóng $\sigma = 1\%$, độ phủ tường của FD đã tụt từ `94% → 51%`; tới $\sigma = 2\%$, **FD sập hoàn toàn (0 tường, lỗi hướng `up` vọt lên 9.43°)**.
- Trong khi đó, dùng trực tiếp `predicted_normal` (có nhiễu góc độc lập ~3°) vẫn tìm được **3 mặt tường (42.5% độ phủ)** với **lỗi hướng thẳng đứng chỉ 0.298°** (chính xác hơn **31×**!) và chạy nhanh hơn ~15–30% ở mức nhiễu thấp vì bỏ qua bước `cv2.blur(p, (7,7))` + `np.cross`.

### 3.2. Đo thực tế trên ảnh phòng `do-sau/phong.jpg` với Metric3D v2 Small
- **Chi phí suy luận ORT khi lấy thêm `predicted_normal` + `normal_confidence`**: gần như **0% (trong biên dao động CPU)**: `3083.6 ms` so với `3268.1 ms` (chạy lặp lại ~3.08–3.36 s), vì toàn bộ backbone ViT được dùng chung!
- **Quy ước dấu tọa độ**: Thực nghiệm căn chỉnh với pháp tuyến sai phân hữu hạn cho thấy `axis_signs_to_room_frame = [-1, -1, -1]` — tức chỉ cần đảo dấu `-predicted_normal` là khớp trực tiếp hệ quy chiếu camera của `room.py` (độ lệch góc trung vị giữa hai trường pháp tuyến trên `phong.jpg` là `18.49°`).
- **Kết quả tìm tường trên `phong.jpg`**: `predicted_normal` tìm được **3 mặt phẳng (34.92% diện tích)** so với **2 mặt phẳng (30.74%)** của sai phân hữu hạn.
- **Lưu ý triển khai thực tế**: Trên `phong.jpg`, vì tìm thêm mặt phẳng thứ 3 (nghiêng/đồ vật), vector `upright` giữa hai nhánh lệch nhau đáng kể nếu không lọc bằng `normal_confidence`. Do đó, khi tích hợp vào sản phẩm, nên **kết hợp mặt nạ `normal_confidence` cao** và kiểm chứng lại trên đủ 184 ảnh + 130 ảnh iPad trước khi bật mặc định.
