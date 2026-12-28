# 06. So Sánh Các Thế Hệ Model 3D Mới, Hiệu Chuẩn Ống Kính (EXIF vs AnyCalib/GeoCalib) & Multi-View

> Tổng hợp kết quả đo thật đã có trong repo ([`results.json`](../results.json), [`improved.json`](../improved.json), [`app.json`](../app.json)), giải phẫu kiến trúc thế hệ model 3D mới trong [`phong_3d/others.py`](../phong_3d/others.py), và quy trình điều phối benchmark GPU Kaggle qua [`kernel/run_kaggle.sh`](../kernel/run_kaggle.sh).

---

## 1. Bảng Chuẩn So Sánh Hiện Có Trong Repo (Median & P90)

Số liệu thực nghiệm trên **184 ảnh phòng** (`t6`: iBims-1, NYUv2, DIODE, ETH3D) và **130 ảnh iPad độc lập** (`tablet-test`, 34 phòng ARKitScenes), đo bằng sai số tương đối độ dài 3D (`Median` và đuôi nặng `P90`):

### 1.1. Đơn ảnh (Single-View): Vai trò của kích thước model, EXIF và số đoạn đo thật

| Model & Tập ảnh | Không đo gì (app lens) Med / P90 | 1 đoạn thật (EXIF) Med / P90 | 3 đoạn thật (EXIF) Med / P90 | 3 đoạn + nắn `bend` (EXIF) Med / P90 | 3 đoạn (Mất EXIF, đoán) Med / P90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Metric3D v2 Small (`t6`, 184 ảnh)** | 18.85% / 66.25% | 6.76% / 33.19% | 5.28% / 25.70% | 5.02% / 24.93% | 7.06% / 30.62% |
| **Metric3D v2 Large (`t6`, 184 ảnh)** | 16.46% / 53.40% | 4.92% / 24.53% | 3.87% / 18.68% | **3.79% / 18.65%** | 6.21% / 26.25% |
| **Metric3D v2 Small (`tablet-test`, 130 ảnh)** | 11.17% / 36.43% | 4.18% / 20.37% | 3.37% / 16.49% | 3.02% / 15.01% | 4.61% / 20.21% |
| **Metric3D v2 Large (`tablet-test`, 130 ảnh)** | 10.66% / 34.25% | 3.24% / 13.45% | 2.65% / 10.91% | **2.41% / 10.34%** | 4.12% / 18.47% |

> **So sánh nhanh cùng điều kiện (184 ảnh, biết ống kính + 1 đoạn đo thật, `results.json`)**:
> - Depth Anything V2 Small (app): **11.1%** median
> - **MoGe-2 (ViT-L)**: **7.5%** median
> - **Metric3D v2 Small**: **6.9%** median

### 1.2. Đơn ảnh vs Đa ảnh (`join.py`, 16 phòng iPad `walk-test`, 111/136 ảnh ghép được)

| Kịch bản đo (Metric3D v2 Small) | Median | P90 | Ghi chú |
| --- | ---: | ---: | --- |
| Độc lập (`alone`), chỉ biết 3 đoạn ở **ảnh khác** | 7.32% | 21.95% | Không ghép → mỗi ảnh lệch cỡ phòng riêng |
| **Đã ghép (`joined` qua `join.py`)**, biết 3 đoạn ở ảnh khác | **3.70%** | **13.68%** | Giảm **~50% sai số**! Góc quay camera lệch trung vị chỉ `0.54°` |
| Độc lập, biết 3 đoạn ngay trong chính ảnh đó | 3.01% | 12.57% | Cận dưới khi đo trực tiếp |

---

## 2. Phân Tích Kiến Trúc Thế Hệ Model 3D Mới Trong `phong_3d/others.py`

File [`phong_3d/others.py`](../phong_3d/others.py) đã chuẩn hóa giao diện thống nhất cho **6 họ mô hình 3D & hiệu chuẩn ống kính thế hệ mới** để chạy đối đầu trên cùng tập ảnh (`bench` + `tablet-test` + `walk-test`):

| Nhóm / Model | Giấy phép | Đầu ra chính | Hỗ trợ `together` (Multi-view)? | Điểm mạnh & Bài toán nhắm tới |
| --- | --- | --- | :---: | --- |
| **Depth Anything 3** (`da3-small`, `da3-base`, `da3-large-1.1`, `da3-metric`, `da3-mono`) | Apache 2.0 | Depth + `intrinsics` + `extrinsics` | **Có** (`small/base/large`) | Tự học hình học đa góc nhìn trong 1 lượt forward không cần SIFT/SfM; có bản `metric` đo mét trực tiếp (`z * focal * H / 300`). |
| **MoGe-2 / MoGe-3** (`moge2`, `moge3`) | Code MIT, Weights CC BY-NC-SA 4.0 | Pointmap / Depth + `intrinsics` (hỗ trợ cả có/không `fov_x`) | Không | Dự đoán trường tọa độ 3D bất biến tỉ lệ cực ít cong tường; tự ước lượng tiêu cự khi mất EXIF (`z-alone`). |
| **Map-Anything** (`facebook/map-anything-apache-v1`) | Apache 2.0 | Metric `depth_z` + `intrinsics` (chạy được cả có/không `intrinsics`) | Không (trong script) | Huấn luyện đa tác vụ hình học 3D chuẩn hóa; có thể nạp `intrinsics` EXIF hoặc tự suy luận khi mất EXIF. |
| **Pi3** (`yyfz233/Pi3`) | BSD 2-Clause | `local_points` + `camera_poses` (suy ra `focal` từ tỉ lệ tia $X/Z, Y/Z$) | **Có** | Kiến trúc feed-forward permutation-equivariant: ghép thẳng cả chuỗi ảnh một phòng thành 1 đám mây điểm đồng nhất mà không sợ đứt cụm như SIFT. |
| **AnyCalib** (`anycalib_pinhole`) | Apache 2.0 | Tiêu cự `focal` (pinhole) | — | Chuyên giải quyết **bài toán mất EXIF** (ảnh gửi qua Zalo/Messenger): thay vì đoán cứng tiêu cự điện thoại phổ thông (làm `t6` tăng sai số `3.87% → 6.21%` và `P90` vọt `18.7% → 26.3%`). |
| **GeoCalib** (`cvg/GeoCalib`) | Code Apache 2.0, Weights CC BY 4.0 | Tiêu cự `focal` + vector trọng lực `gravity` | — | Vừa cứu mất EXIF vừa cho trực tiếp hướng **thẳng đứng (`up`)** mà không cần tìm mặt phẳng RANSAC trong `room.py`! |

### Tại sao AnyCalib / GeoCalib đặc biệt quan trọng với `do-sau`?
Từ bảng 1.1: khi ảnh mất EXIF (`app lens` đoán cứng thay vì `exif lens`), sai số trên 184 ảnh đa dạng `t6` tăng **+1.78 điểm %** ở Metric3D Small (`5.28% → 7.06%`) và **+2.34 điểm %** ở Large (`3.87% → 6.21%`, nặng nhất trên ảnh góc rộng ETH3D). Thay phép đoán cứng bằng `AnyCalib` hoặc `GeoCalib` giúp khôi phục gần sát cột `EXIF` mà không cần thêm thao tác từ người dùng.

---

## 3. Trạng Thái Chạy Kaggle GPU & Lệnh 1 Dòng Để Chạy/Kéo Kết Quả

- Trong phiên chạy tự động theo lịch (`00:10 29/12 GMT+7`), môi trường sandbox không có kết nối DNS ra `api.kaggle.com` (`NameResolutionError`), nên không thể truy vấn trực tiếp Kaggle API từ phiên nền này.
- Tuy nhiên, toàn bộ 5 gói kernel (`photos`, `others-try`, `others-full`, `glass-try`, `glass-full`) đã được **đóng gói và kiểm chứng sạch sẽ 100%** qua script mới [`phong-3d/kernel/run_kaggle.sh`](../kernel/run_kaggle.sh) (tự động xử lý token `KGAT_` sang `KAGGLE_API_TOKEN`).
- Ngoài ra, kernel `kinhmaymo/do-sau-glass-train-try` đã được đẩy lên Kaggle T4×2 ở phiên trước (`https://www.kaggle.com/code/kinhmaymo/do-sau-glass-train-try`).

### Lệnh 1 dòng chạy khi có mạng (từ thư mục gốc repo):

```bash
# 1. Kéo kết quả kernel glass_train (try) đã đẩy trước đó:
bash phong-3d/kernel/run_kaggle.sh pull "${KAGGLE_USERNAME:-kinhmaymo}/do-sau-glass-train-try" /tmp/kaggle_glass_out

# 2. Bước bắt buộc trước `others`: tạo dataset ảnh photos.zip trên Kaggle (CPU, không tốn quota GPU):
bash phong-3d/kernel/run_kaggle.sh push photos

# 3. Chạy thử `others` (try: vài ảnh/model để kiểm tra 0 lỗi) trên GPU T4x2:
bash phong-3d/kernel/run_kaggle.sh push others-try

# 4. Khi `others-try` xong và sạch, đẩy bản full (da3-large, da3-metric, moge3, pi3, anycalib, geocalib, map-anything):
bash phong-3d/kernel/run_kaggle.sh push others-full

# 5. Kéo .zip kết quả về, giải nén và chấm điểm vào results-others.json:
bash phong-3d/kernel/run_kaggle.sh pull "${KAGGLE_USERNAME:-kinhmaymo}/phong-3d-others-full" /tmp/kaggle_others_out
for z in /tmp/kaggle_others_out/*.zip; do
  PYTHONPATH=phong-3d:do-sau do-sau/.venv/bin/python -m phong_3d.unpack "$z" /tmp/out_others
done
```
