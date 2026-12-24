# Phòng 3D

Bàn thử cho câu hỏi: từ **một ảnh** chụp phòng, dựng lại phòng 3D có số đo thật được đến đâu, và sai ở chỗ nào?
Đây chưa phải app. Nó đo mô hình độ sâu của app [Độ Sâu](../do-sau) để biết nên cải thiện chỗ nào trước.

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

Chưa đo: ảnh điện thoại thật, gương, kính trong ảnh thật, ghép nhiều ảnh khi chưa biết vị trí máy.
Khoảng bù của app từng được chỉnh trên 300 ảnh có cả NYUv2, DIODE và ETH3D, chỉ iBims-1 là hoàn toàn mới với nó.

Hai nguyên nhân đầu ngang nhau, và thứ tự đổi theo nguồn ảnh. Con số cũng phụ thuộc cách bốc khoảng cách: xem mục `drawn` trong kết quả.
Bốc mọi cặp điểm ở bất kỳ đâu trong ảnh thì sai khoảng 10%, bốc toàn cặp gần nhau thì khoảng 20%.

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

Ảnh của các bộ dữ liệu không nằm trong repo.
