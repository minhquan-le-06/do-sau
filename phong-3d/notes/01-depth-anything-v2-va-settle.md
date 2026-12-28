# 01. Depth Anything V2 Small, `settle()`, `beyond()` và Tối Ưu CPU

> Bài ghi chép giải phẫu luồng ước lượng độ sâu tương đối trong [`do-sau/do_sau/model.py`](../../do-sau/do_sau/model.py) và [`do-sau/do_sau/imaging.py`](../../do-sau/do_sau/imaging.py), kèm số liệu đo thực nghiệm trên Intel Xeon Platinum 8581C (4 vCPU, 15.63 GB RAM, ONNX Runtime 1.32.0 CPU).

---

## 1. Kiến trúc DINOv2 ViT-Small + DPT Head

Model nền của app Độ Sâu là **Depth Anything V2 Small** (`depth-anything-v2-small-afb6a5c2.onnx`, dung lượng **94.47 MiB** / 99.06 MB, **24.71 triệu tham số**):

1. **Tiền xử lý ảnh ([`model.py`](../../do-sau/do_sau/model.py))**:
   - Hàm `input_size(width, height, short_side)` tính kích thước đầu vào sao cho cạnh ngắn gần `short_side` (`nhanh=252`, `vua=518`, `ky=770`), tỉ lệ khung hình bị chặn ở `MAX_ASPECT = 2.0` (tránh bùng nổ bộ nhớ ở ảnh panorama), và **cả hai cạnh đều là bội số của `PATCH = 14`**.
   - Chuẩn hóa ImageNet:
     $$x_{\text{norm}} = \frac{x / 255 - \mu}{\sigma}, \quad \mu = (0.485, 0.456, 0.406), \quad \sigma = (0.229, 0.224, 0.225)$$
2. **Backbone DINOv2 ViT-Small**:
   - Ảnh kích thước $H \times W$ được cắt thành $N = \frac{H}{14} \times \frac{W}{14}$ patch tokens (ví dụ ảnh `4:3` ở mức `vua` là $518 \times 686 \Rightarrow 37 \times 49 = 1813$ tokens; ảnh `16:9` là $518 \times 924 \Rightarrow 37 \times 66 = 2442$ tokens).
   - 12 tầng Transformer Encoder với Multi-Head Self-Attention độ phức tạp $O(N^2 d)$ và MLP mở rộng $4\times$ với hàm kích hoạt `BiasGelu`.
   - **Hệ quả phần cứng rõ rệt trên thực nghiệm**: khi đổi tỉ lệ ảnh từ `4:3` ($1813$ tokens) sang `16:9` ($2442$ tokens, tăng $+34.7\%$ số token), độ trễ `p50` nhảy từ **765.1 ms** lên **1285.2 ms** (**+68.0%**), khớp sát quy luật bình phương $(1.347)^2 \approx 1.81$ của Self-Attention!
3. **Decoder DPT (Dense Prediction Transformer)**:
   - Trích xuất feature maps từ 4 tầng trung gian của ViT, đưa qua các khối `Reassemble` (`Conv 1x1` + `ConvTranspose` / `Resize`) và hợp nhất đa tỉ lệ (`FeatureFusionBlock`) để trả về bản đồ **nghịch đảo độ sâu tương đối** $d(u, v)$ (giá trị càng lớn càng gần camera).

---

## 2. Giải phẫu `settle(fine, broad)` — Khắc phục hiện tượng "cong tường" ở đầu vào phân giải cao

Trong `DepthModel.predict(photo, detail="ky")` ([`model.py`](../../do-sau/do_sau/model.py)), chế độ `ky` **không** chỉ chạy một lần ở `770px`, mà chạy model **hai lần**:
- `fine` ở `short_side = 770` (mép cành cây, dây điện cực sắc, nhưng trường nhìn tương đối của từng patch bị thu hẹp nên dễ làm cong nền phẳng/tường trống).
- `broad` ở `short_side = 518` (đúng độ phân giải lúc huấn luyện DINOv2, giữ bố cục gần–xa toàn cục chuẩn nhất: DA-2K đạt **95.3%**).

Hàm `settle(fine, broad)` ghép **tần số cao của `fine`** lên **tần số thấp của `broad`** theo 3 bước toán học gọn gàng:

1. **Khớp phương sai tuyến tính toàn cục (Least-Squares Affine Alignment)**:
   $$\alpha = \frac{\operatorname{Cov}(\text{fine}, \text{broad})}{\operatorname{Var}(\text{fine})}, \qquad \text{fine}' = (\text{fine} - \bar{f}) \cdot \alpha + \bar{b}$$
   Nếu $\alpha \le 0$ (hai bản đồ bất đồng hoàn toàn), trả thẳng về `broad`.
2. **Trích xuất trường lệch tần số thấp trên lưới thô ~20 ô (`cv2.INTER_AREA`)**:
   $$\Delta_{\text{coarse}} = \operatorname{Downsample}_{20 \times (20 \cdot \text{AR})}(\text{broad} - \text{fine}')$$
3. **Bù mượt lại lên ảnh gốc (`cv2.INTER_CUBIC`)**:
   $$\text{settled} = \text{fine}' + \operatorname{Upsample}_{\text{cubic}}(\Delta_{\text{coarse}})$$

Nhờ phép tách tần số này (tương đương bộ lọc thông thấp trên phần dư $\text{broad} - \text{fine}'$), các chi tiết biên mảnh ở `770px` được giữ nguyên vẹn trong khi các mảng tường rộng bị uốn về đúng hình học toàn cục của `518px`.

---

## 3. Giải phẫu `beyond(raw)` — Từ độ sâu tương đối sang khoảng cách tỉ lệ

Depth Anything V2 chỉ trả ra nghịch đảo độ sâu sai khác một phép biến đổi affine chưa biết:
$$\frac{1}{Z(u, v)} \approx s \cdot (d_{\text{norm}}(u, v) + c)$$
trong đó $d_{\text{norm}} \in [0, 1]$ do `imaging.normalise(raw)` tạo ra, còn hằng số dịch $c$ (`beyond`) biểu thị "điểm xa nhất trong ảnh xa đến mức nào":
- Nếu ảnh có bầu trời hoặc con đường dài, điểm xa nhất tiến ra vô cực ($Z_{\max} \to \infty \Rightarrow c \to 0$).
- Nếu ảnh chụp trong phòng kín, bức tường xa nhất vẫn hữu hạn ($c$ lớn).

Hàm `imaging.beyond(raw)` ([`imaging.py`](../../do-sau/do_sau/imaging.py)) tận dụng một phát hiện thực nghiệm rất tinh tế: giá trị nhỏ nhất **trước chuẩn hóa** `low = raw.min()` mang thông tin về khoảng cách nền!
$$c = 0.03 + 8 \cdot \frac{\max(\text{raw}_{\min}, 0)}{\text{raw}_{\max} - \text{raw}_{\min}}$$
Hệ số $(0.03, 8)$ được khớp trên 300 ảnh có độ sâu đo laser (trong nhà + ngoài trời), giúp sai số trung vị khoảng cách quy đổi giảm từ **13%** (khi dùng 1 hằng số $c$ cố định) xuống **6%**. Ngoài ra, `imaging.spread(depth)` nén 1% điểm quá gần (ví dụ mép bàn/cành cây sát ống kính) vào dải $[0.9, 1.0]$ để 99% cảnh còn lại chiếm $[0.0, 0.9]$, giữ nguyên thứ tự gần–xa (đơn điệu) nhưng tăng độ tương phản thị giác cho bản đồ màu và xóa phông.

---

## 4. Số liệu đo thực tế: Profiling, Thread Scaling & Graph Optimization

Kết quả trích từ [`results-hw.json`](../results-hw.json) (đo bằng `python -m phong_3d.profile_hw`):

### 4.1. Độ trễ theo tỉ lệ ảnh & Bộ nhớ
| Tỉ lệ ảnh | Kích thước tensor (`vua`) | Tokens ($N$) | `p50` (ms) | `p95` (ms) | Cold Load (ms) | Peak RSS (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `3:4` dọc | `686 × 518` | 1,813 | 795.5 | 815.9 | 202.4 | 1517.7 |
| `4:3` ngang | `518 × 686` | 1,813 | 765.1 | 821.0 | 202.4 | 1517.7 |
| `16:9` rộng | `518 × 924` | 2,442 | 1285.2 | 1367.1 | 202.4 | 1517.7 |

### 4.2. Phân rã toán tử ONNX Runtime (`4:3`)
| Toán tử (Op) | Tổng thời gian (ms) | Tỉ trọng (%) | Số lần gọi |
| --- | ---: | ---: | ---: |
| `MatMul` | 759.45 | **33.2%** | 120 |
| `FusedMatMul` | 464.00 | **20.3%** | 24 |
| `Resize` | 234.41 | 10.2% | 10 |
| `Conv` | 171.11 | 7.5% | 62 |
| `BiasGelu` | 130.63 | 5.7% | 24 |
| `Softmax` | 130.52 | 5.7% | 24 |
| `ReorderInput` | 122.83 | 5.4% | 20 |
| `Transpose` | 65.58 | 2.9% | 114 |

**Nhận xét**: `MatMul` + `FusedMatMul` chiếm **53.5%** tổng thời gian tính toán — đây chính là đích nhắm số 1 cho nén trọng số / lượng tử hóa.

### 4.3. Thread Scaling & `GraphOptimizationLevel` (`4:3`)
| Cấu hình | `p50` (ms) | `p95` (ms) | Tăng tốc | Load (ms) |
| --- | ---: | ---: | ---: | ---: |
| `intra_op = 1` | 1979.5 | 2743.4 | 1.00× | 184.5 |
| `intra_op = 2` | 1229.8 | 1233.3 | 1.61× | 191.5 |
| `intra_op = 4` | 799.4 | 897.8 | **2.48×** | 187.4 |
| `ORT_DISABLE_ALL` (4T) | 854.6 | 890.5 | 1.00× | 139.6 |
| `ORT_ENABLE_BASIC` (4T) | 802.4 | 810.9 | 1.07× | 144.3 |
| `ORT_ENABLE_ALL` (4T) | 769.5 | 799.5 | **1.11×** | 188.2 |

---

## 5. Kết quả Lượng tử hóa (Quantization Pareto trên 9 ảnh thực)

Trích từ [`results-quant.json`](../results-quant.json) (đo bằng `python -m phong_3d.quantize --models da2`):

| Biến thể | Size (MB) | Tỉ lệ | `p50` (ms) | Speedup | Peak RSS (MB) | Spearman $\rho$ | Norm MAE | Norm RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP32 (gốc)** | 94.47 | 1.00× | 761.8 | 1.00× | 1172.2 | 1.00000 | 0.00000 | 0.00000 |
| **Dynamic INT8 (`MatMul`/`Gemm`)** | **33.75** | **0.36×** | **748.0** | **1.02×** | **1024.9** | **0.99768** | **0.01828** | **0.02355** |
| Static INT8 QDQ (MinMax) | 25.87 | 0.27× | 718.9 | 1.06× | 846.6 | 0.64457 | 0.19569 | 0.22328 |
| Mixed-Precision QDQ (giữ Conv+đầu/cuối FP32) | 38.46 | 0.41× | 806.3 | 0.94× | 1091.8 | 0.64232 | 0.19295 | 0.22033 |

### Phân tích cơ chế đằng sau bảng số liệu:
1. **Dynamic INT8 là điểm tối ưu Pareto rõ rệt cho Depth Anything V2 Small**: giảm **64% dung lượng tệp** (`94.47 → 33.75 MB`), giảm **147 MB Peak RSS** (`1172 → 1025 MB`), không chậm đi (`1.02×`), trong khi bảo toàn thứ tự độ sâu gần như tuyệt đối (**Spearman = 0.99768**, Norm MAE chỉ 1.8%). Lý do là phép lượng tử hóa động tính hệ số `scale/zero_point` **theo từng token/hàng tại thời điểm chạy**, tránh bị hỏng bởi ngoại lai giữa các ảnh khác nhau.
2. **Tại sao Static INT8 QDQ (MinMax) sập độ chính xác ($\rho = 0.645$)?**
   - Các backbone **DINOv2 Vision Transformer** nổi tiếng có hiện tượng *massive activation outliers* ở một số kênh cố định trong các khối Transformer MLP/Attention.
   - Khi dùng hiệu chuẩn tĩnh `MinMax` trên toàn tensor kích hoạt, dải 256 mức của `UINT8` bị kéo giãn theo các điểm ngoại lai lớn gấp hàng chục lần, khiến 99% giá trị kích hoạt bình thường bị nén vào chỉ vài mức rời rạc — gây sai lệch nặng ngay cả khi đã loại trừ toàn bộ tầng `Conv` và các tầng đầu/cuối (`mixed_precision` vẫn chỉ đạt $\rho = 0.642$ vì chính các khối `MatMul` bên trong ViT bị sập).
   - Muốn dùng Static INT8 cho ViT cần thuật toán nén ngoại lai như **SmoothQuant**, **Percentile/Entropy calibration**, hoặc **QAT** (Quantization-Aware Training); còn với PTQ nhanh gọn trên CPU, **Dynamic INT8 trên `MatMul/Gemm`** là lựa chọn tốt nhất.
