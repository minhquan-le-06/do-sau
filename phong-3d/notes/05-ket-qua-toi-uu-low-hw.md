# 05. Báo Cáo Tổng Hợp Thực Nghiệm Tối Ưu Phần Cứng Thấp (CPU-Only) & Bảng Pareto

> Tổng hợp toàn bộ số liệu đo thật trên môi trường Remote Agent (**Intel Xeon Platinum 8581C @ 2.10 GHz, 4 vCPU, 15.63 GB RAM, Linux 6.18, Python 3.12, ONNX Runtime 1.32.0 CPU**) từ các bộ công cụ mới triển khai: `profile_hw.py`, `quantize.py`, `edge_bench.py`, `ab_bench.py`, cùng trạng thái điều phối GPU Kaggle.

---

## 1. Bức Tranh Tổng Thể Phần Cứng Thấp (`results-hw.json`)

| Model | Dung lượng (MiB) | Tham số (M) | Cold Load (ms) | Peak RSS (MB) | `3:4` p50 (ms) | `4:3` p50 (ms) | `16:9` p50 (ms) | Top-2 Operators (`4:3`) | Speedup 4T vs 1T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Depth Anything V2 Small** | 94.47 | 24.71 | 202.4 | 1517.7 | 795.5 | 765.1 | 1285.2 | `MatMul`+`FusedMatMul` (**53.5%**) | **2.48×** |
| **`mep.onnx`** (Edge CNN) | 1.14 | 0.29 | 9.6 | 812.2 | 139.9 | 141.1 | 107.5 | `Conv` (40.8%), `Transpose` (21.4%) | **2.56×** |
| **Metric3D v2 Small** | 143.76 | 37.50 | 377.6 | 1582.1 | 2427.1 | 2285.5 | 2308.5 | `FusedMatMul`+`MatMul` (**45.1%**), `Conv` (16.3%) | **2.88×** |

### Các nút cổ chai phần cứng cốt lõi phát hiện được:
1. **Hiệu ứng $O(N^2)$ theo tỉ lệ khung hình trên ViT**: `da2-small` chạy ảnh `16:9` (`518×924`, 2442 tokens) chậm hơn **+68%** so với `4:3` (`518×686`, 1813 tokens).
2. **Lãng phí 56.6% diện tích padding cố định trên Metric3D**: ảnh dọc `3:4` có vùng ảnh thật chỉ `462×616` trong khung `616×1064`, khiến độ trễ vẫn kẹt ở `2.43 s`.
3. **Bùng nổ bộ nhớ kích hoạt trên CNN nhỏ**: `mep.onnx` chỉ nặng **1.14 MiB** trọng số nhưng Peak RSS khi chạy ở `1280×960` lên tới **321–812 MB** do tensor kích hoạt trung gian và `Transpose`/`ReorderInput` chiếm tới **33.7%** thời gian.
4. **Hiệu quả của `GraphOptimizationLevel`**: bật `ORT_ENABLE_ALL` tăng tốc **1.74×** cho `mep.onnx` (`244.4 → 140.2 ms`) và **1.11×** cho `da2-small` (`854.6 → 769.5 ms`), trong khi trên `metric3d-small` mức `ENABLE_BASIC` (`2493.5 ms`, load `219.9 ms`) cân bằng tốt hơn `ENABLE_ALL` (`2577.3 ms`, load `351.4 ms`).

---

## 2. Bảng Pareto Lượng Tử Hóa (`results-quant.json`)

| Model | Biến thể | Size (MB) | Tỉ lệ | `p50` (ms) | Speedup | Peak RSS (MB) | Chất lượng so với FP32 | Đánh giá Pareto |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **`da2`** | FP32 | 94.47 | 1.00× | 761.8 | 1.00× | 1172.2 | $\rho=1.0000$, MAE `0.000` | Chuẩn gốc |
| **`da2`** | **Dynamic INT8** | **33.75** | **0.36×** | **748.0** | **1.02×** | **1024.9** | **$\rho=0.9977$, MAE `0.018`** | **Thắng tuyệt đối (Khuyên dùng)** |
| **`da2`** | Static INT8 QDQ | 25.87 | 0.27× | 718.9 | 1.06× | 846.6 | $\rho=0.6446$, MAE `0.196` | Hỏng nặng (ViT outliers) |
| **`da2`** | Mixed-Precision | 38.46 | 0.41× | 806.3 | 0.94× | 1091.8 | $\rho=0.6423$, MAE `0.193` | Hỏng (nội bộ ViT `MatMul` vẫn bị MinMax) |
| **`mep`** | **FP32** | **1.14** | 1.00× | **127.4** | **1.00×** | 728.3 | Edge MAE `0.000` | **Nhanh nhất (Khuyên dùng)** |
| **`mep`** | Dynamic INT8 | 0.35 | 0.30× | 347.2 | 0.37× | 879.0 | Edge MAE `0.014` | Chậm 2.7× (`ConvInteger` overhead) |
| **`mep`** | Static INT8 QDQ | 0.35 | 0.31× | 161.7 | 0.79× | 626.6 | Edge MAE `0.031` | Giảm RAM nhưng sai biên nhiều |
| **`mep`** | **Mixed-Precision** | 0.42 | 0.37× | 157.0 | 0.81× | **594.9** | Edge MAE `0.020` | **Tốt nhất nếu cần ép RAM (-133 MB)** |
| **`metric3d`** | **FP32** | **143.76** | 1.00× | **2498.9** | **1.00×** | 1554.4 | AbsRel `0.00%`, $\rho=1.000$ | **Bắt buộc giữ FP32/FP16** |
| **`metric3d`** | Dynamic INT8 | 72.93 | 0.51× | 2693.1 | 0.93× | 1203.5 | AbsRel `102.6%`, $\rho=0.816$ | Sai mét nghiêm trọng |
| **`metric3d`** | Static INT8 QDQ | 39.60 | 0.28× | 2727.0 | 0.92× | 1802.8 | AbsRel `365.1%`, $\rho=0.181$ | Sập hoàn toàn + tăng RAM |

> **Ghi chú kỹ thuật về `metric3d` Mixed-Precision**: trong đồ thị ONNX của `metric3d-v2-small`, hầu hết các node đều mang tiền tố `/depth_model/...`, nên bộ lọc từ khóa `"depth"` trong `identify_sensitive_nodes` giữ lại gần như toàn bộ đồ thị (`143.72 MB`), tương đương FP32. Vì ngay cả `dynamic_int8` (chỉ quantize `MatMul/Gemm`) đã gây AbsRel `102.6%`, PTQ INT8 không khả thi cho Metric3D v2 nếu không có SmoothQuant/QAT.

---

## 3. Tổng Hợp 3 Thí Nghiệm Tối Ưu Thuật Toán A/B (`results-edge.json` & `results-ab.json`)

| Hạng mục A/B | Phương án thắng / kết luận | Độ trễ | Bộ nhớ (Peak RSS) | Độ chính xác |
| --- | --- | --- | --- | --- |
| **A/B 1: `mep.onnx` (`1280×960`)** | **Dense** thắng tốc độ; **Sparse-Tile `128×128`** thắng RAM; **Fast Guided Filter** thắng tốc độ cực đại nhưng mất chất lượng | Dense `152.1 ms` vs Sparse `247.1 ms` vs FGF `35.6 ms` (**4.28×**) | Sparse `174.1 MB` (**-46%** vs Dense `321.4 MB`) | Sparse IoU `0.954–0.975` (MAE `0.01–0.02`); FGF IoU `0.627` (MAE `0.294`) |
| **A/B 2: `predicted_normal` (`room.py`)** | **`-predicted_normal`** miễn phí về thời gian chạy ORT (~0% overhead) và chống nhiễu vượt trội | ORT overhead `~0 ms`; `walls()` nhanh hơn **15–30%** ở nhiễu thấp | Không tốn thêm model | Nhiễu $\sigma=2\%$: FD sập (`0` tường, lỗi `9.43°`) vs `pred_normal` tìm **3 tường, lỗi `0.298°`** (**31× chính xác hơn**) |
| **A/B 3: Tiled RootSIFT (`join.py`)** | **Tiled `chunk=256` (đã merge vào `join.py`)** thắng tuyệt đối cả RAM lẫn tốc độ | `2496.6 ms → 261.4 ms` (**9.55× nhanh hơn**) | Peak Delta `+553.6 MB → +33.7 MB` (**16.4× ít RAM hơn**) | **Bit-for-bit giống hệt 100%** |

---

## 4. Trạng Thái Điều Phối GPU Kaggle (`kernel/build.py`)

- **Xác thực Kaggle API**: Môi trường có sẵn `KAGGLE_USERNAME` và token `KGAT_...` trong `KAGGLE_KEY`. Lưu ý: phiên bản Kaggle CLI hiện tại yêu cầu truyền token `KGAT_` qua biến `KAGGLE_API_TOKEN` (không dùng `KAGGLE_KEY` cũ):
  ```bash
  KAGGLE_API_TOKEN="$KAGGLE_KEY" KAGGLE_KEY="" do-sau/.venv/bin/kaggle kernels list --mine
  ```
- **Job đã khởi chạy**: Đã đóng gói và đẩy thành công kernel huấn luyện mạng nhận diện kính chế độ chạy thử (`try`, 2 phút GPU) lên Kaggle T4×2:
  - Lệnh đã chạy:
    ```bash
    do-sau/.venv/bin/python phong-3d/kernel/build.py glass_train /tmp/kaggle_glass_try "${KAGGLE_USERNAME}/do-sau-glass-train-try" try
    KAGGLE_API_TOKEN="$KAGGLE_KEY" KAGGLE_KEY="" do-sau/.venv/bin/kaggle kernels push -p /tmp/kaggle_glass_try --accelerator NvidiaTeslaT4
    ```
  - URL theo dõi: `https://www.kaggle.com/code/kinhmaymo/do-sau-glass-train-try`
  - Tại thời điểm tổng kết, kernel đang ở trạng thái `KernelWorkerStatus.QUEUED` (chờ slot GPU T4×2 miễn phí của Kaggle).
- **Hướng dẫn kéo kết quả & chạy bản `full` sau khi kernel chạy xong**:
  ```bash
  # 1. Kiểm tra trạng thái và tải kết quả bản try (.onnx + log)
  KAGGLE_API_TOKEN="$KAGGLE_KEY" KAGGLE_KEY="" do-sau/.venv/bin/kaggle kernels status "${KAGGLE_USERNAME}/do-sau-glass-train-try"
  KAGGLE_API_TOKEN="$KAGGLE_KEY" KAGGLE_KEY="" do-sau/.venv/bin/kaggle kernels output "${KAGGLE_USERNAME}/do-sau-glass-train-try" -p /tmp/kaggle_glass_out

  # 2. Khi bản try ổn, đẩy bản full (45 phút T4x2):
  do-sau/.venv/bin/python phong-3d/kernel/build.py glass_train /tmp/kaggle_glass_full "${KAGGLE_USERNAME}/do-sau-glass-train-full"
  KAGGLE_API_TOKEN="$KAGGLE_KEY" KAGGLE_KEY="" do-sau/.venv/bin/kaggle kernels push -p /tmp/kaggle_glass_full --accelerator NvidiaTeslaT4

  # 3. Nếu muốn chạy benchmark đa mô hình (da3-large, moge3, pi3, anycalib, geocalib):
  #    Bước 3a: tạo kernel photos (CPU) để gom dataset photos.zip
  do-sau/.venv/bin/python phong-3d/kernel/build.py photos /tmp/kaggle_photos "${KAGGLE_USERNAME}/phong-3d-photos"
  KAGGLE_API_TOKEN="$KAGGLE_KEY" KAGGLE_KEY="" do-sau/.venv/bin/kaggle kernels push -p /tmp/kaggle_photos
  #    Bước 3b: chạy others (try trước, rồi full) trỏ vào kernel photos vừa tạo
  do-sau/.venv/bin/python phong-3d/kernel/build.py others /tmp/kaggle_others "${KAGGLE_USERNAME}/phong-3d-others-try" try "from=${KAGGLE_USERNAME}/phong-3d-photos"
  KAGGLE_API_TOKEN="$KAGGLE_KEY" KAGGLE_KEY="" do-sau/.venv/bin/kaggle kernels push -p /tmp/kaggle_others --accelerator NvidiaTeslaT4
  ```

---

## 5. Năm Bài Học Rút Ra Cho Triển Khai CV Trên Phần Cứng Thấp

1. **Đừng lượng tử hóa mù quáng**: cùng là ViT-Small, `Dynamic INT8` cực kỳ xuất sắc trên **Depth Anything V2** (giảm 64% dung lượng, $\rho=0.9977$) nhưng lại phá hỏng **Metric3D v2** (AbsRel 102.6%); còn trên CNN nhỏ `mep.onnx`, Dynamic INT8 làm chậm tới **2.7×**! Luôn đo Pareto đầy đủ (Size, Latency, Peak RSS, Accuracy).
2. **Cache locality thường thắng cả Big-O trên CPU**: Tiled RootSIFT trong `join.py` có cùng số phép nhân $O(NMd)$ với Dense, nhưng chỉ bằng việc giữ khối `256 × 6000` gọn trong L3 Cache, nó giảm **16.4× Peak RAM** và chạy **nhanh hơn 9.6–10.7×** mà vẫn bit-exact 100%!
3. **Chú ý hệ số phình halo khi làm Sparse-Tile Inference**: cắt tile với viền chống seam khiến diện tích tính toán nhân lên $(1 + 2p/T)^2$; nếu mật độ biên $> 40\%$ và ONNX bị khóa `batch=1`, Sparse-Tile sẽ giảm mạnh RAM (**-46%**) nhưng chậm hơn Dense về thời gian.
4. **Tận dụng tối đa đầu ra có sẵn của backbone**: `predicted_normal` của Metric3D v2 gần như miễn phí về thời gian suy luận vì dùng chung backbone ViT, nhưng mang lại khả năng chống nhiễu gợn độ sâu vượt trội so với pháp tuyến sai phân hữu hạn.
5. **Đo Peak RSS bằng tiến trình cô lập (`VmHWM`)**: mọi benchmark bộ nhớ trong repo (`profile_hw.py`, `quantize.py`, `edge_bench.py`, `ab_bench.py`) đều đo trong subprocess sạch để tách bạch đúng đỉnh RAM thực tế của từng model/thuật toán, tránh nhiễu từ bộ cấp phát bộ nhớ của các phép đo trước đó.
