# Phòng 3D

Bàn thử cho câu hỏi: từ **một ảnh** chụp phòng, dựng lại phòng 3D có số đo thật được đến đâu, và sai ở chỗ nào?
Đây là bàn đo, không phải app. Phần đã đo tốt nay nằm trong tab **Phòng** của app [Độ Sâu](../do-sau); thư mục này lấy code đo phòng từ chính app để thử tiếp.

Kết quả đo ngày 24/12/2026 nằm trong [`results.json`](results.json).

## Đã biết gì

Cách đơn giản nhất (mô hình của app, một độ dài biết trước) cho sai số ở giữa **11,9%**. Chia theo nguyên nhân:

| Nguyên nhân | Góp | Ghi chú |
| --- | --- | --- |
| Cỡ phòng, vì chỉ biết một độ dài | 3,7 điểm % | ba đoạn dài tốt hơn một đoạn ngắn |
| Lỗi của chính mô hình | 3,7 | gần một nửa là cả mảng phòng lệch từ từ |
| Khoảng bù phải đoán | 3,2 | nặng nhất ở 17,5% số ảnh mà app không có gì để đoán: sai 25% thay vì 10% |
| Ống kính phải đoán | 1,3 | ảnh góc rộng (ETH3D) là 3,5 |

So trên cùng 184 ảnh, khi đều biết ống kính và một độ dài: mô hình của app sai 11,1%, Metric3D 6,9%, MoGe-2 7,5%.
Nhiều ảnh cùng phòng lệch nhau 9,3% khoảng cách, và khoảng một nửa số điểm trên kính bị nhìn xuyên qua.

Chưa đo: gương và kính trong ảnh thật.
Khoảng bù của app từng được chỉnh trên 300 ảnh có cả NYUv2, DIODE và ETH3D, chỉ iBims-1 là hoàn toàn mới với nó.

Hai nguyên nhân đầu ngang nhau, và thứ tự đổi theo nguồn ảnh. Con số cũng phụ thuộc cách bốc khoảng cách: xem mục `drawn` trong kết quả.
Bốc mọi cặp điểm ở bất kỳ đâu trong ảnh thì sai khoảng 10%, bốc toàn cặp gần nhau thì khoảng 20%.

## Cải thiện, đêm 24/12/2026

Lấy Metric3D v2 làm nền, thêm từng cách một rồi đo lại trên cùng ảnh và cùng các độ dài. Không huấn luyện gì. Số liệu ở [`improved.json`](improved.json).

| Sai số ở giữa | 184 ảnh cũ | 130 ảnh iPad, 34 phòng |
| --- | --- | --- |
| Bản Small, biết đúng ống kính, 1 độ dài biết trước | 6,7% | 4,2% |
| Ống kính theo EXIF, 3 độ dài | 5,3% | 3,4% |
| thêm: nắn hình bằng góc vuông và bằng chính 3 độ dài đó | 4,8% | 2,8% |
| thêm: đổi sang bản Large | **3,8%** | **2,3%** |
| như trên với 5 độ dài | 3,3% | 2,1% |

- **Bản Large** cùng giấy phép mở, tệp 1,6 GB, mất khoảng 20 giây một ảnh trên CPU 4 nhân (bản Small khoảng 5 giây). Riêng hình dạng, khi biết đúng cỡ phòng:
  sai 2,9% thay vì 3,9% trên ảnh cũ, 2,1% thay vì 2,6% trên ảnh iPad.
- **Nắn hình** với bản Large chỉ còn giúp ít trên ảnh cũ (3,9% xuống 3,8%), rõ hơn trên ảnh iPad (2,7% xuống 2,3%).
- **Mất EXIF** thì phải đoán ống kính điện thoại thường gặp. Trước khi nắn hình, bản Large sai 6,8% thay vì 3,9% trên 184 ảnh cũ, 3,0% thay vì 2,7% trên ảnh iPad;
  bản Small 7,8% thay vì 5,3% và 3,8% thay vì 3,4%. Ảnh iPad mất ít hơn vì ống kính iPad gần với ống kính được đoán.
- **Không đo gì cả:** ảnh iPad sai khoảng 8%, 184 ảnh cũ sai 15%. Muốn chính xác thì vẫn phải đo vài đoạn.
- **Nhiều ảnh một phòng** ([`join.py`](phong_3d/join.py)), không cần biết máy đứng đâu: nếu chỉ đo ở một ảnh rồi tính độ dài ở ảnh khác, sai số giảm từ 4,9% xuống 3,2%
  với bản Large, từ 7,3% xuống 3,7% với bản Small (16 phòng iPad). Con số này chỉ tính 111 ảnh ghép được trong 136 ảnh. Ảnh của một phòng có thể ghép thành vài nhóm rời;
  chỉ các ảnh trong cùng một nhóm mới dùng chung số đo. Ghép không làm hình dạng trong từng ảnh đúng hơn.
- **Kính** ([`glass.py`](phong_3d/glass.py)), trên 33 ảnh dựng bằng máy tính: bản Small nhìn xuyên 57% số điểm trên kính. Dựng lại tấm kính theo khung thì còn 34% nếu có người
  chỉ chỗ có kính, 42% nếu để một mô hình mở (CLIPSeg) tự tìm. Mô hình đó tìm còn kém, nên chỗ khác trong phòng sai thêm một chút (4,1% thành 4,5%).

Đã thử mà không giữ: soi gương ảnh rồi lấy trung bình (tốt hơn khoảng 0,1 điểm trên ảnh để chốt, tốn gấp đôi thời gian), khung vừa khít ảnh (kém hơn với bản Large),
để từng ảnh tự cong thêm khi ghép (hình dạng xấu đi).

## Trong app, 25/12/2026

Đo lại qua chính máy chủ và mã trang của app ([`app.json`](app.json), [`phong_3d/app.py`](phong_3d/app.py)): mở tệp ảnh có ghi ống kính, biết 3 độ dài.

| Sai số ở giữa | 184 ảnh cũ | 130 ảnh iPad |
| --- | --- | --- |
| Bản Small: bàn đo / trong app | 4,8% / 4,9% | 2,8% / 2,9% |
| Bản Large: bàn đo / trong app | 3,8% / 3,8% | 2,3% / 2,4% |

- Độ sâu lấy từ lần chạy trước (`--kept`). So với mô hình chạy thật trong app: 6 ảnh bản Small giống hệt, 8 ảnh bản Large lệch 0,02%.
- App kém bàn đo một chút là do cách xử lý mép vật dưới đây. Tắt nó đi thì hai bên bằng nhau (thử trên 46 ảnh, bản Small).
- **Bấm sát mép vật** ([`corners.py`](phong_3d/corners.py)): ở mép, độ sâu trượt dần từ vật ra nền, nên app lấy phía gần hơn. Người bấm lệch tối đa 2 điểm trên ảnh rộng 640 thì
  độ sâu ở mép sai 5,9% thay vì 8,1% (ảnh cũ, bản Large), 3,1% thay vì 4,5% (ảnh iPad). Ba ngưỡng được chốt trên các ảnh chỉnh thử.

Cần biết khi đọc các số này:

- Cách nắn hình được chốt trên 171 ảnh khác của bốn nguồn cũ; bản mô hình được chốt trên 366 ảnh khác của bốn nguồn đó và 133 ảnh iPad của các phòng khác.
  Khoảng một nửa của 184 ảnh cũ chụp cùng cảnh với các ảnh dùng để chốt, nên cột iPad (phòng hoàn toàn khác) là phép thử độc lập hơn.
- EXIF ở đây là giả lập (tiêu cự thật làm tròn đến mm), vì ảnh của các bộ dữ liệu không có EXIF.
- Ảnh iPad là khung hình cắt từ video, chọn theo quét laser là nhìn ngang và thấy được phòng. Người dùng được coi là đo và bấm điểm chính xác.
- Chưa có phòng ở Việt Nam, chưa thử kính trong ảnh thật.

## Chạy nhanh hơn, 01/01/2027

Hơn nửa công sức của Metric3D với một ảnh dọc là dành cho phần khung trống quanh ảnh. Để mạng chỉ xem vài ô trống làm đại diện thì bản Lớn chạy
7,7 giây thay vì 14,2 giây, bản Nhỏ 1,3 giây thay vì 2,9 giây (ảnh dọc, CPU 4 nhân). Khi biết 3 đoạn, sai số độ dài đổi không quá 0,03 điểm %
trên 314 ảnh, và không quá 0,01 điểm trên riêng 51 ảnh dọc.
Không huấn luyện gì. Cách làm, số liệu và phần chưa biết: [ghi chú 08](notes/08-metric3d-bo-phan-vien-trong.md), [`results-lean.json`](results-lean.json).

## Vì sao cần ba thứ đó

Mô hình không trả ra mét. Nó trả ra `d`, và chỉ hứa rằng `1 / khoảng cách = cỡ × (d + khoảng bù)`.

- **Khoảng bù** sai thì phòng quá sâu hoặc quá nông, góc vuông thành góc tù hoặc nhọn. Tường vẫn phẳng, chỉ xoay đi.
- **Cỡ** sai thì cả phòng to lên hoặc nhỏ lại.
- **Tiêu cự ống kính** sai thì chiều ngang và chiều sâu không còn đúng tỉ lệ với nhau.

Cách chia nguyên nhân: thay từng thứ bằng giá trị thật, theo mọi thứ tự, rồi lấy trung bình mức sai giảm được (giá trị Shapley).

## Chạy lại

Trong thư mục `phong-3d`, với thư viện của `../do-sau` đã cài:

1. Tải dữ liệu vào một thư mục ngoài repo, ở đây gọi là `DATA`:
   - từ [monocular-geometry-evaluation](https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation): `iBims-1.zip`, `NYUv2.zip`, `DIODE.zip`, `ETH3D.zip`, giải nén tại chỗ;
   - vị trí máy ảnh từ [PeterDAI/eth3d](https://huggingface.co/datasets/PeterDAI/eth3d): `<cảnh>/dslr_calibration_undistorted/images.txt` vào `DATA/eth3d_poses/<cảnh>/`;
   - phòng có kính từ [LayeredDepth-Syn](https://huggingface.co/datasets/princeton-vl/LayeredDepth-Syn): tệp validation đầu tiên thành `DATA/glass/validation-0.parquet`.
2. Chạy mô hình. Với CPU 4 nhân, mỗi ảnh mất 1 đến 8 giây:
   ```
   python -m phong_3d.predict app DATA OUT
   python -m phong_3d.predict da2-metric DATA OUT
   python -m phong_3d.predict metric3d DATA OUT --part 0/3
   python -m phong_3d.predict moge2 DATA OUT --part 0/3
   ```
   Thêm `--glass` cho phòng có kính. Ba mô hình sau cần `torch`, `transformers`, `huggingface_hub` và code của [MoGe](https://github.com/microsoft/MoGe).
3. Tính kết quả (khoảng 4 phút), rồi làm trang xem:
   ```
   python -m phong_3d.bench DATA OUT results.json
   python -m phong_3d.page DATA OUT results.json trang.html iBims-1/livingroom_14 NYUv2/00385
   ```

4. Phần cải thiện. Ảnh iPad lấy từ bản [ARKitScenes](https://huggingface.co/datasets/rerun/arkitscenes-rrd) (cần `rerun-sdk` và `av`):
   ```
   python -m phong_3d.tablet DATA --rooms 60 --photos 5
   python -m phong_3d.tablet DATA --rooms 30 --photos 10 --walk
   python -m phong_3d.predict metric3d DATA OUT
   python -m phong_3d.predict metric3d DATA OUT --tablet tablet-test walk-test walk-tune
   python -m phong_3d.steps DATA OUT lens.json --photos t6          # rồi tune, tablet-test
   python -m phong_3d.rooms DATA OUT join.json --photos walk-test   # rồi walk-tune
   python -m phong_3d.predict metric3d DATA OUT --glass
   python -m phong_3d.glass_check DATA OUT glass.json               # cần tokenizers
   ```
   Bản Large chạy trên GPU của Kaggle trong khoảng 3 giờ (gồm cả bản Small và các cách hỏi khác):
   ```
   python kernel/build.py shapes THU_MUC tai-khoan/ten-kernel       # rồi kaggle kernels push -p THU_MUC --accelerator NvidiaTeslaT4
   python -m phong_3d.unpack large.zip OUT                          # tệp kernel trả về
   python -m phong_3d.steps DATA OUT large.json --photos t6 --model large-base --against metric3d
   ```
   Không có GPU thì `python -m phong_3d.predict large-base DATA OUT` cho cùng kết quả, 20 giây một ảnh.

5. Qua app:
   ```
   python -m phong_3d.app DATA app.json --model nho                         # chạy thật, khoảng 4 giây một ảnh
   python -m phong_3d.app DATA app.json --model lon --kept OUT large-base   # dùng độ sâu đã có ở bước 4
   python -m phong_3d.corners DATA OUT --model large-base --photos t6
   ```

`python -m phong_3d.borrow DATA OUT` thử ghép hai mô hình trên 184 ảnh: mô hình của app sai 11,6%, thêm khoảng bù mượn từ Metric3D còn 8,3%,
nhưng chỉ dùng Metric3D thì còn 7,2%. Ở đây lấy sai số giữa của từng ảnh trước, nên khác bảng so mô hình một chút.
`python -m phong_3d.focal_check DATA` kiểm tra tiêu cự ghi trong dữ liệu bằng các góc vuông của phòng đo thật.
Bài thử chạy trên phòng tự dựng đã biết đáp án: `python -m pytest -q`.

## Giấy phép

| Mô hình | Giấy phép |
| --- | --- |
| Depth Anything V2 Small, bản của app và bản cho ra mét | Apache 2.0 |
| Metric3D v2 | BSD-2 cho code gốc; tệp ONNX ghi CC0 |
| MoGe-2 | CC BY-NC-SA 4.0 cho trọng số, nên chỉ để so sánh |

ARKitScenes (Apple) cho dùng cá nhân, phi thương mại. ScanNet++ cũng có ảnh iPhone kèm quét laser nhưng phải nộp đơn, nên không dùng.

Ảnh của các bộ dữ liệu không nằm trong repo.
