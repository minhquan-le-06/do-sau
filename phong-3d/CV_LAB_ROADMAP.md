# CV & Low-Hardware Optimization Lab Roadmap (`do-sau` + `phong-3d`)

Tài liệu này định hướng các thí nghiệm nghiên cứu model Computer Vision và tối ưu hóa cho phần cứng thấp (CPU-only, RAM hạn chế) trên repo này. Mục tiêu là **học sâu, đo đạc khoa học, và tối ưu model** (không tập trung vào app/deployment/UI).

## Môi trường chạy trên Remote Agent
- Python venv: `do-sau/.venv/bin/python` (đã cài `do-sau/requirements-dev.txt`, `kaggle`, `onnx`, `psutil`, `huggingface_hub`).
- Luôn chạy test hồi quy bằng:
  - `cd do-sau && .venv/bin/python -m pytest -q tests/test_do_sau_imaging.py tests/test_do_sau_server.py tests/test_do_sau_rooms.py tests/test_do_sau_web.py`
  - `cd phong-3d && ../do-sau/.venv/bin/python -m pytest -q`

## Các hạng mục nghiên cứu & triển khai

### 1. Bộ đo hiệu năng phần cứng thấp (`phong-3d/phong_3d/profile_hw.py`)
- Đo chuẩn hóa cho bất kỳ model ONNX nào (`Depth Anything V2 Small`, `mep.onnx`, `Metric3D v2 Small` và các bản lượng tử hóa):
  - Dung lượng tệp (MB), số tham số, kích thước input.
  - Cold-start load time, warm latency (`p50` / `p95`) theo nhiều tỉ lệ ảnh (`3:4` dọc, `4:3` ngang, `16:9` rộng).
  - Peak RSS RAM (dùng `psutil.Process().memory_info().rss` hoặc `/proc/self/status` `VmHWM`).
  - **ONNX Runtime Operator-Level Profiling** (`options.enable_profiling = True`): tổng hợp top-10 toán tử tốn thời gian nhất (`MatMul`, `Conv`, `LayerNormalization`, `Resize`, `Softmax`, ...).
  - **Thread Scaling Sweep**: đo `intra_op_num_threads ∈ {1, 2, 4, max_cores}` và so sánh `GraphOptimizationLevel` (`DISABLE_ALL` vs `ENABLE_BASIC` vs `ENABLE_ALL`).
- Xuất kết quả dạng JSON + bảng Markdown gọn gàng.

### 2. Lab lượng tử hóa & nén model (`phong-3d/phong_3d/quantize.py`)
- Dùng `onnxruntime.quantization` thử nghiệm trên `Depth Anything V2 Small` (`99 MB` FP32), `mep.onnx` (`1,2 MB` FP32), và (nếu đủ thời gian/RAM) `Metric3D v2 Small` (`151 MB` FP32):
  - So sánh **FP32** vs **Dynamic INT8** (`quantize_dynamic`) vs **Static INT8 QDQ** (`quantize_static`, calibration trên bộ ảnh mẫu/tổng hợp hoặc subset thực) vs **Mixed-Precision** (giữ FP32 ở tầng đầu `patch_embed` / tầng cuối `DPT head` hoặc `LayerNorm`, chỉ quantize các khối `MatMul`/`Conv` nặng).
- Đo đồng thời **Pareto Accuracy vs Latency vs Peak RAM vs Model Size**:
  - Với `Depth Anything V2 Small`: so Spearman rank correlation & MAE/RMSE so với FP32 trên tập ảnh đa dạng (bao gồm `skimage.data.stereo_motorcycle` và ảnh mẫu) + DA-2K nếu có.
  - Với `mep.onnx`: so MAE vùng biên so với bản FP32.
- Lưu ý: không commit file `.onnx` lớn lên git (lưu vào thư mục tạm hoặc thư mục bị `.gitignore`).

### 3. Thực nghiệm A/B tối ưu thuật toán CV có sẵn
- **A/B 1 — `mep.onnx` Sparse-Tile Inference vs Dense vs Fast Guided Filter** (`phong-3d/phong_3d/edge_bench.py`):
  - Hiện `mep.onnx` chạy dense trên 100% ảnh `1280×960` dù chỉ có tác dụng tại ~10% biên nhảy độ sâu.
  - Cài đặt phiên bản **Sparse-Tile** (chỉ cắt các tile có `depth_gap > threshold`, có padding biên chống seam, chạy `mep.onnx` rồi ghép lại) và cài thêm baseline cổ điển **Fast Guided Filter** (He et al., 0 tham số neural).
  - So sánh trực diện: Latency, Peak RAM, và sai số vùng biên so với dense `mep.onnx`.
- **A/B 2 — Khai thác `predicted_normal` của Metric3D v2 trong `room.py`**:
  - Hiện `do-sau/do_sau/metric.py` chỉ lấy `predicted_depth`, bỏ qua `predicted_normal` có sẵn trong cùng file ONNX.
  - Viết module/thí nghiệm so sánh tìm mặt phẳng (`walls`) và hướng thẳng đứng (`upright`) dùng `predicted_normal` vs pháp tuyến sai phân hữu hạn hiện tại (cả tốc độ và độ ổn định trên phòng tổng hợp có nhiễu depth).
- **A/B 3 — Tối ưu bộ nhớ `join.py` (Tiled RootSIFT Matching)**:
  - Thay ma trận `one.looks @ other.looks.T` (144 MB cho `6000×6000`) bằng block/chunked matching, xác minh kết quả bit-for-bit giống hệt trên `phong-3d/tests/test_better.py` và đo Peak RAM giảm được.

### 4. Điều phối GPU Kaggle (nếu `KAGGLE_USERNAME` & `KAGGLE_KEY` đã được cấu hình)
- Kiểm tra xem `kaggle` CLI đã xác thực được chưa (`kaggle kernels list --mine` hoặc tương đương).
- Nếu có credential Kaggle hợp lệ:
  - Dùng `kernel/build.py` đẩy chạy thử (`try` trước rồi `full` nếu kịp) cho `others` (`da3-large`, `da3-metric`, `anycalib`, `geocalib`, `moge3`, `pi3`) hoặc `glass_train`, kéo kết quả `.zip` về bằng `kaggle kernels output`, chạy `phong_3d/unpack.py` + `steps.py` và ghi số liệu vào báo cáo.
- Nếu chưa có credential Kaggle hoặc chưa có dataset `DATA`: bỏ qua bước chạy Kaggle một cách sạch sẽ, ghi chú rõ phần nào đã chạy được trên Remote CPU và hướng dẫn lệnh chạy Kaggle sau.

### 5. Bộ tài liệu giải phẫu model & kết quả thực nghiệm (`phong-3d/notes/`)
Viết các bài ghi chép kỹ thuật sâu, rõ ràng bằng tiếng Việt (kèm công thức, kiến trúc, giải thích code trực tiếp trong repo và bảng số liệu đo thật) để đọc và vọc lại sau:
1. `phong-3d/notes/01-depth-anything-v2-va-settle.md` — Giải phẫu DINOv2+DPT, `settle()`, `beyond()`, và kết quả benchmark quantization/threading.
2. `phong-3d/notes/02-mep-edge-matting-cnn.md` — Giải phẫu kiến trúc 1,2 MB `mep.onnx`, inductive bias `PixelUnshuffle` + multi-scale depth contrast, so sánh Dense vs Sparse-Tile vs Fast Guided Filter.
3. `phong-3d/notes/03-metric3d-va-hinh-hoc-phong.md` — Canonical Camera Space Transform, bài toán 56% padding waste trên ViT, `predicted_normal`, RANSAC + Levenberg-Marquardt trong `room.py`, và power-law bend trong `straight.py`.
4. `phong-3d/notes/04-multiview-sfm-va-kinh.md` — Giải phẫu `join.py` (RootSIFT → SQPnP → Kruskal MST → Sparse BA `lsmr`), `glass.py` / `glass_train.py`, và hướng nâng cấp (XFeat, RGB-D-N glass, DA3/Pi3).
5. `phong-3d/notes/05-ket-qua-toi-uu-low-hw.md` — Báo cáo tổng hợp toàn bộ số liệu đo thật từ `profile_hw.py`, `quantize.py`, `edge_bench.py` (và Kaggle nếu chạy được) + bảng Pareto và bài học rút ra cho phần cứng thấp.
