# 02. Giải Phẫu Mạng Tách Mép `mep.onnx` (1,14 MiB) — Dense vs Sparse-Tile vs Fast Guided Filter

> Bài ghi chép giải phẫu kiến trúc CNN siêu nhẹ trong [`do-sau/tests/train_edges.py`](../../do-sau/tests/train_edges.py) và [`do-sau/do_sau/model.py`](../../do-sau/do_sau/model.py), cùng kết quả thực nghiệm A/B trong [`phong-3d/phong_3d/edge_bench.py`](../phong_3d/edge_bench.py).

---

## 1. Tại sao cần `mep.onnx` dù đã có Depth Anything V2?

Bản đồ độ sâu từ ViT (patch $14 \times 14$) có hai điểm yếu cố hữu tại biên vật thể:
1. **Biên bị lệch 3–10 pixel** hoặc "nhòe bậc thang" quanh tóc, lông thú, lá cây, khe tay.
2. Trong tab **Xóa phông** (bokeh) và **Nghịch** (che khuất vật thể 3D), sai lệch vài pixel ở mép vật tạo viền hào quang (*halo*) hoặc làm nền lẫn vào người.

Thay vì chạy một model Alpha Matting nặng hàng trăm MB, repo tự huấn luyện mạng `Edges` ([`train_edges.py`](../../do-sau/tests/train_edges.py)) chỉ **290.000 tham số (1,14 MiB FP32)** trên P3M-10k + AM-2k. Kết quả đo trên 125 ảnh chân dung: lỗi vùng biên giảm từ `4.0 → 2.8` (lấy nét người) và `6.2 → 4.0` (lấy nét nền).

---

## 2. Inductive Bias thông minh của kiến trúc `Edges`

Điểm xuất sắc nhất của `mep.onnx` nằm ở **biểu diễn đầu vào 22 kênh** ngay đầu hàm `Edges.forward(photo, depth)`:

1. **Giảm phân giải không mất thông tin bằng `PixelUnshuffle(2)`**:
   - Ảnh RGB `(1, 3, H, W)` $\xrightarrow{\text{PixelUnshuffle}(2)}$ `(1, 12, H/2, W/2)` — giữ nguyên toàn bộ điểm ảnh gốc nhưng giảm ngay $4\times$ diện tích không gian cho toàn bộ backbone CNN phía sau!
   - Cuối mạng dùng `PixelShuffle(2)` để khôi phục đúng độ phân giải $H \times W$.
2. **Đặc trưng tương phản độ sâu đa tỉ lệ bất biến dịch chuyển (Multi-scale Local Depth Contrast)**:
   - Tại độ phân giải $1/2$, mạng tính cực đại (`near`) và cực tiểu (`far`) cục bộ bằng **MaxPool tách chiều 1D** (`highest(x, reach)` = `1×(2r+1)` rồi `(2r+1)×1`, độ phức tạp $O(r)$ thay vì $O(r^2)$):
     - Quy mô gần (`reach = 5` ở 1/2 res $\approx 10$ px gốc): `near`, `far`
     - Quy mô rộng (`reach = 7` tiếp theo $\approx 24$ px gốc): `near2`, `far2`
   - Độ sâu từng điểm $p = \text{PixelUnshuffle}(\text{depth}, 2)$ (4 kênh) được chuẩn hóa cục bộ về $[0, 1]$ theo **hai cửa sổ**:
     $$\text{at} = \frac{p - \text{far}}{\text{near} - \text{far} + 0.02}, \qquad \text{at}_2 = \frac{p - \text{far}_2}{\text{near}_2 - \text{far}_2 + 0.02}$$
   - Ghép thành **22 kênh đầu vào**: `12` (RGB unshuffled) + `4` (`at - 0.5`) + `4` (`at2 - 0.5`) + `1` (`near - far`) + `1` (`near2 - far2`).
3. **Encoder–Decoder Depthwise-Separable + Residual Prior**:
   - Khối `Block(c, spread)` dùng **Depthwise Conv $5 \times 5$** (có giãn nở `dilation ∈ {1, 2, 3}` ở tầng đáy `c=96`) + Inverted Bottleneck `1×1 (c → 2c → c)` với ReLU.
   - **Skip connection trực tiếp từ độ sâu**:
     $$\hat{y} = \sigma\Big(\text{PixelShuffle}\big(f_{\text{CNN}}(x) + \tau \cdot (\text{at} - 0.5)\big)\Big), \quad \tau_{\text{init}} = 4.0$$
     Nhờ tham số học được `self.trust` ($\tau$), mạng chỉ cần học **phần hiệu chỉnh biên theo màu sắc** thay vì phải tái tạo lại toàn bộ ranh giới độ sâu từ đầu!
4. **Hàm mất mát thông minh (`loss_of`)**:
   - Chỉ phạt mạnh tại các điểm biên mà bản đồ độ sâu *thực sự nhìn thấy* (`valid`), nhân đôi trọng số ở vùng bán trong suốt (`0.03 < matte < 0.97`), cộng thêm sai phân đạo hàm bậc 1 theo chiều dọc/ngang (`share.diff - matte.diff`) để giữ mép tóc sắc nét.

---

## 3. Profiling Phần Cứng Thấp của `mep.onnx`

Trích từ [`results-hw.json`](../results-hw.json) (đo tại `1280×960` trên 4 vCPU Xeon):

| Toán tử (Op) | Tổng thời gian (ms) | Tỉ trọng (%) | Số lần gọi |
| --- | ---: | ---: | ---: |
| `Conv` | 390.69 | **40.8%** | 60 |
| `Transpose` | 204.53 | **21.4%** | 4 |
| `ReorderInput` | 117.53 | **12.3%** | 4 |
| `Concat` | 57.92 | 6.0% | 2 |
| `MaxPool` | 44.20 | 4.6% | 20 |
| `Sub` | 43.34 | 4.5% | 14 |

**Phát hiện đáng giá**:
- Dù file trọng số chỉ **1.14 MiB**, Peak RSS lên tới **812.2 MB** (khi chạy full `profile_hw`) / **321.4 MB** (khi chạy đơn lẻ trong `edge_bench`) vì **bộ nhớ kích hoạt (activation tensors)** ở độ phân giải $1280 \times 960$ lớn gấp hàng trăm lần trọng số!
- `Transpose` (21.4%) + `ReorderInput` (12.3%) chiếm tới **1/3 thời gian chạy** — chủ yếu do `PixelUnshuffle` / `PixelShuffle` chuyển đổi bố cục bộ nhớ NCHW $\leftrightarrow$ NCHWc.
- Bật `ORT_ENABLE_ALL` tăng tốc **1.74×** so với `ORT_DISABLE_ALL` (`244.4 ms → 140.2 ms`), và `intra_op = 4` đạt **2.56×** so với 1 luồng (`353.6 ms → 138.4 ms`).

---

## 4. Kết quả Thực nghiệm A/B: Dense vs Sparse-Tile vs Fast Guided Filter

Trích từ [`results-edge.json`](../results-edge.json) (`1280×960`, trung bình trên 6 ảnh thực: `phong.jpg`, `man-hinh.jpg`, `nghich.jpg`, `coffee`, `astronaut`, `stereo_left`, so với tham chiếu Dense `mep.onnx` trên dải biên `depth_gap > 0.05`):

| Phương pháp | `p50` (ms) | `p95` (ms) | Speedup | Peak RSS (MB) | Active Tiles (%) | Edge MAE | Edge RMSE | Edge IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dense `mep.onnx`** (baseline) | **152.1** | 189.0 | 1.00× | 321.4 | 100.0% | 0.00000 | 0.00000 | 1.0000 |
| **Sparse-Tile `128×128`, `pad=24`** | 247.1 | 277.7 | 0.62× | **174.1** | 68.3% | 0.01959 | 0.06182 | 0.9543 |
| **Sparse-Tile `160×160`, `pad=24`** | 225.9 | 282.3 | 0.67× | 176.3 | 79.9% | 0.01607 | 0.05441 | 0.9646 |
| **Sparse-Tile `256×256`, `pad=32`** | 242.9 | 269.5 | 0.63× | 193.8 | 89.2% | **0.00956** | **0.03785** | **0.9753** |
| **Fast Guided Filter (RGB, 0 params)** | **35.6** | **41.2** | **4.28×** | 188.2 | 100.0% | 0.29410 | 0.32654 | 0.6268 |

### 3 bài học kỹ thuật cực kỳ quan trọng từ số liệu thật:
1. **Sparse-Tile cắt giảm tới 46% Peak RSS RAM (`321.4 → 174.1 MB`)** trong khi giữ chất lượng biên gần như y hệt Dense (**Edge MAE = 0.0096–0.0196**, **IoU = 0.954–0.975**). Đây là vũ khí cực tốt cho thiết bị cực thiếu RAM (trình duyệt WASM di động hoặc máy RAM 2–4 GB).
2. **Tại sao Sparse-Tile lại CHẬM hơn Dense về latency (`226–247 ms` vs `152 ms`) trên ảnh tự nhiên?**
   - Thứ nhất, trên ảnh phòng/đồ vật thực tế, các bước nhảy độ sâu phân bố rải khắp khung hình nên có tới **68.3% ô `128×128`** (và **89.2% ô `256×256`**) bị kích hoạt.
   - Thứ hai, để tránh vết ghép (*seam*) do trường nhìn `mep.onnx` rộng ~24 px, mỗi ô `128×128` phải cộng thêm viền `pad=24` mỗi bên thành `176×176`, gây hệ số **phình diện tích chồng lấn** $(176/128)^2 = \mathbf{1.89\times}$! Tổng số pixel phải chạy CNN thực tế là $68.3\% \times 1.89 = \mathbf{129\%}$ (nhiều hơn cả Dense!), cộng thêm `mep.onnx` được xuất với **static `batch=1`** buộc gọi `session.run()` tuần tự ~41 lần.
   - **Điểm hòa vốn (break-even)**: Sparse-Tile chỉ thắng Dense về tốc độ khi tỉ lệ ô kích hoạt $< 40\%$ (ảnh chân dung nền phẳng) hoặc khi xuất lại ONNX với dynamic batch để gộp tất cả active tiles thành 1 lần gọi ORT.
3. **Fast Guided Filter nhanh gấp 4.28× (`35.6 ms`) nhưng không thể thay thế `mep.onnx`**:
   - Với **Edge MAE = 0.294** và **IoU = 0.627**, mô hình tuyến tính cục bộ $q = a^\top I + b$ bất lực khi tiền cảnh và hậu cảnh có màu gần nhau hoặc khi bản đồ độ sâu gốc lệch 5–10 px so với mép thật. Nó chỉ phù hợp làm **chế độ dự phòng siêu nhanh** trên phần cứng quá yếu.

---

## 5. Lượng tử hóa `mep.onnx` (Trích từ [`results-quant.json`](../results-quant.json))

| Biến thể | Size (MB) | `p50` (ms) | Speedup | Peak RSS (MB) | Edge MAE | Full MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP32 (gốc)** | 1.14 | **127.4** | 1.00× | 728.3 | 0.00000 | 0.00000 |
| Dynamic INT8 | 0.35 | 347.2 | 0.37× | 879.0 | 0.01441 | 0.02171 |
| Static INT8 QDQ | 0.35 | 161.7 | 0.79× | 626.6 | 0.03061 | 0.04131 |
| **Mixed-Precision QDQ** | 0.42 | 157.0 | 0.81× | **594.9** | **0.01971** | 0.03299 |

- **Kết luận**: Với CNN depthwise-separable nhỏ như `mep.onnx`, **giữ FP32 là tối ưu nhất về tốc độ** (`127.4 ms`) vì overhead lượng tử hóa động (`ConvInteger`) làm chậm **2.7×** (`347.2 ms`). Chỉ khi cần ép RAM tối đa, Mixed-Precision QDQ (giữ tầng đầu/cuối FP32) giúp giảm **133 MB Peak RSS** và giảm **36% Edge MAE** so với Static QDQ thuần (`0.0306 → 0.0197`).
