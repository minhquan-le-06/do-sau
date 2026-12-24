# Phòng 3D

Bàn thử cho câu hỏi: từ **một ảnh** chụp phòng, dựng lại phòng 3D có số đo thật được đến đâu, và sai ở chỗ nào?
Đây chưa phải app. Nó đo mô hình độ sâu của app [Độ Sâu](../do-sau) để biết nên cải thiện chỗ nào, rồi đo từng cải thiện.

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

Lấy Metric3D v2 Small làm nền, mỗi lần đổi một thứ rồi đo lại trên cùng ảnh và cùng các độ dài. Số liệu ở [`improved.json`](improved.json).
Các lựa chọn được chốt trên 171 ảnh khác của cùng bốn nguồn, rồi mới đo trên hai cột dưới đây. Gần một nửa của 184 ảnh cũ chụp cùng cảnh với
các ảnh dùng để chốt, nên cột iPad (phòng hoàn toàn khác) là phép thử độc lập hơn.

| Sai số ở giữa | 184 ảnh cũ | 130 ảnh iPad, 34 phòng |
| --- | --- | --- |
| Biết đúng ống kính, 1 độ dài biết trước | 6,7% | 4,2% |
| Ống kính theo EXIF, 3 độ dài | 5,3% | 3,4% |
| thêm: tường gần vuông góc thì nắn cho vuông | 4,9% | 3,0% |
| thêm: 3 độ dài đó cũng dùng để nắn độ cong | **4,8%** | **2,8%** |
| như trên với 5 độ dài | 4,3% | 2,5% |

- **Mất EXIF:** phải đoán ống kính điện thoại thường gặp thì 184 ảnh cũ sai 7,8% thay vì 5,3%, thiệt hơn nhiều so với phần nắn hình gỡ lại được.
  Ảnh iPad thì chỉ sai 3,8% thay vì 3,4%, ít hơn phần nắn hình gỡ được (0,55 điểm), vì ống kính iPad gần với ống kính được đoán.
- **Không đo gì cả:** ảnh iPad sai 8,6%, 184 ảnh cũ sai 18%.
- **Nhiều ảnh một phòng** ([`join.py`](phong_3d/join.py)), không cần biết máy đứng đâu: nếu chỉ đo ở một ảnh rồi tính độ dài ở ảnh khác, sai số giảm từ 7,2% xuống 3,4%
  (16 phòng iPad). Con số này chỉ tính 79 ảnh ghép được trong 136 ảnh; 57 ảnh còn lại không đủ chỗ chung nên không được lợi gì. Ghép không làm hình dạng trong từng ảnh đúng hơn.
- **Kính** ([`glass.py`](phong_3d/glass.py)): chưa giải được. Có người chỉ chỗ có kính thì dựng lại được một phần theo khung, mới thử trên ảnh dựng bằng máy tính; tự tìm kính thì chưa.

Cần biết khi đọc các số này: EXIF ở đây là giả lập (tiêu cự thật làm tròn đến mm), vì ảnh của các bộ dữ liệu không có EXIF. Ảnh iPad là khung hình cắt từ video,
chọn theo quét laser là nhìn ngang và thấy được phòng. Người dùng được coi là đo và bấm điểm chính xác. Chưa có phòng ở Việt Nam.

## Vì sao cần ba thứ đó

Mô hình không trả ra mét. Nó trả ra `d`, và chỉ hứa rằng `1 / khoảng cách = cỡ × (d + khoảng bù)`.

- **Khoảng bù** sai thì phòng quá sâu hoặc quá nông, góc vuông thành góc tù hoặc nhọn. Tường vẫn phẳng, chỉ xoay đi.
- **Cỡ** sai thì cả phòng to lên hoặc nhỏ lại.
- **Tiêu cự ống kính** sai thì chiều ngang và chiều sâu không còn đúng tỉ lệ với nhau.

Cách chia nguyên nhân: thay từng thứ bằng giá trị thật, theo mọi thứ tự, rồi lấy trung bình mức sai giảm được (giá trị Shapley).

## Chạy lại

Trong thư mục `projects/phong-3d`, với thư viện của `../do-sau` đã cài:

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
