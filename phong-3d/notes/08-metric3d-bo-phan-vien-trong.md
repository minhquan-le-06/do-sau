# 08. Metric3D không tốn sức cho phần viền trống quanh ảnh

Đo ngày 01/01/2027. Số liệu nằm trong [`results-lean.json`](../results-lean.json), mã ở [`phong_3d/lean.py`](../phong_3d/lean.py).
[Ghi chú 07](07-vit-token-va-padding-optimization.md) thấy một bộ encoder dựng lại chạy nhanh hơn nhiều khi bỏ phần viền, nhưng chưa thử trên Metric3D thật
và chưa đo sai số độ dài. Ghi chú này trả lời hai câu đó.

## Kết luận ngắn

- **Có, và gần như không mất gì.** Với ảnh dọc, bản Nhỏ chạy 1,1 giây thay vì 2,9 giây, bản Lớn 7,7 giây thay vì 14,2 giây. Ảnh ngang 4:3 nhanh hơn 1,2 đến 1,3 lần.
  Bản Lớn cần 2,3 đến 3,0 GB bộ nhớ thay vì 3,7 GB.
- **Sai số độ dài đổi từ −0,02 đến +0,04 điểm %** khi biết 3 đoạn, trên 314 ảnh kiểm tra. Ngưỡng đặt trước là +0,2, nên app dùng cách này.
- **Bỏ hẳn ô trống thì không được:** độ sâu của ảnh dọc lệch khoảng 6%, ảnh tệ nhất 36%.

## 1. Vì sao có phần thừa

Metric3D học trên khung 616 × 1064 điểm. Ảnh khác tỉ lệ được đặt vào giữa khung, phần còn lại tô một màu. Mạng chia khung thành 3.344 ô vuông và so
**mọi ô với mọi ô**, nên ô trống tốn công y như ô có ảnh:

| Ảnh | Ô trống trong khung |
| --- | ---: |
| Dọc 3:4 | 55% |
| Ngang 4:3 | 21% |
| Ngang 16:9 | 0% |

## 2. Vì sao không bỏ hẳn được

Bỏ hết ô trống thì nhanh nhất, nhưng độ sâu lệch hẳn. Mạng đã quen chia một phần chú ý cho các ô trống; thiếu chúng thì phần chú ý đó dồn sang ô có ảnh.

Cách sửa: giữ lại **một ít ô trống làm đại diện**. Mỗi ô đại diện được tính bằng đúng số ô mà nó thay, bằng cách cộng `ln(số ô)` vào điểm chú ý trước softmax
(cách của ToMe, Bolya và cộng sự, ICLR 2023). Trọng số của mạng giữ nguyên, không huấn luyện gì.

Lệch so với bản gốc, bản Nhỏ, trên 45 ảnh iPad để chỉnh thử (ảnh ở giữa / ảnh tệ nhất):

| Cách | Độ sâu, ảnh dọc | Độ sâu, ảnh ngang iPad | Hình dạng, ảnh dọc |
| --- | --- | --- | --- |
| bỏ hết ô trống | 5,79% / 35,59% | 3,56% / 16,07% | 1,97% / 7,04% |
| giữ 1/4, có tính số ô | 0,07% / 0,35% | 0,07% / 0,15% | 0,03% / 0,12% |
| giữ 1/4, phần sau chỉ xem quanh ảnh | 0,12% / 0,62% | 0,07% / 0,18% | 0,07% / 0,20% |
| giữ 1/16, có tính số ô | 0,45% / 1,73% | 0,13% / 0,62% | 0,23% / 0,75% |
| giữ 1/16, phần sau chỉ xem quanh ảnh | 0,47% / 1,86% | 0,15% / 0,62% | 0,25% / 0,70% |

"Hình dạng" là độ lệch còn lại sau khi chỉnh cho cùng cỡ. Tên cách: số sau `giữ 1/…` là giữ một ô trong mỗi bao nhiêu ô trống.

- Với hai cách được chọn ở mục 3, chỗ lệch nặng (trên 30%) chiếm 0,04 đến 0,2% số điểm, và 90 đến 98% trong đó nằm ở 6 hàng điểm ngoài cùng của ảnh.
- Phần sau của mạng (từ ô ra độ sâu) cũng chỉ cần xem ảnh và 2 ô viền quanh ảnh, thay vì cả khung.

## 3. Chọn cách nào

Quy tắc đặt trước khi chấm ảnh kiểm tra: lấy cách nhanh nhất mà sai số độ dài trên ảnh chỉnh thử (biết 3 đoạn) tăng tối đa 0,1 điểm % ở đầu trên của khoảng 95%.

| | giữ 1/16 | giữ 1/4 |
| --- | --- | --- |
| Nhỏ, 46 ảnh bốn nguồn cũ | +0,01 [−0,01; +0,04] | −0,02 [−0,05; +0,02] |
| Nhỏ, 45 ảnh iPad | +0,02 [−0,04; +0,07] | +0,01 [−0,02; +0,03] |
| Lớn, 46 ảnh bốn nguồn cũ | +0,34 [+0,23; +0,48] | +0,04 [−0,02; +0,10] |
| Lớn, 45 ảnh iPad | +0,03 [−0,06; +0,13] | −0,02 [−0,05; +0,01] |

Vì vậy **bản Nhỏ giữ 1/16, bản Lớn giữ 1/4**. Bản Lớn nhạy hơn hẳn với việc thiếu ô trống; tôi chưa biết vì sao.

## 4. Kết quả trên ảnh kiểm tra

Cách đo giống hệt [`app.json`](../app.json): qua chính máy chủ và mã trang của app, cùng ảnh, cùng các độ dài. Sai số ở giữa, đơn vị %; chênh lệch tính theo cặp,
trong ngoặc vuông là khoảng 95% khi rút lại theo cảnh.

Ngưỡng đặt trước khi thấy số: với 3 đoạn đã biết và biết ống kính, sai số ở giữa tăng **tối đa 0,2 điểm** trên cả hai tập thì mới đưa vào app.

| Biết ống kính | Mô hình | Gốc | Bỏ bớt ô trống | Chênh lệch | 10% tệ nhất, gốc / mới |
| --- | --- | ---: | ---: | --- | --- |
| 3 đoạn đã biết | Nhỏ, 184 ảnh | 4,90 | 4,91 | **+0,01** [−0,01; +0,03] | 25,6 / 25,6 |
| 3 đoạn đã biết | Nhỏ, 130 ảnh iPad | 2,85 | 2,90 | **+0,04** [+0,01; +0,08] | 14,7 / 15,2 |
| 3 đoạn đã biết | Lớn, 184 ảnh | 3,83 | 3,86 | **+0,03** [+0,01; +0,06] | 19,6 / 19,8 |
| 3 đoạn đã biết | Lớn, 130 ảnh iPad | 2,37 | 2,35 | **−0,02** [−0,05; +0,01] | 10,9 / 10,5 |
| 1 đoạn | Nhỏ, 184 ảnh | 6,40 | 6,42 | +0,03 [−0,04; +0,06] | 34,4 / 34,4 |
| 1 đoạn | Nhỏ, 130 ảnh iPad | 3,82 | 3,88 | +0,06 [0,00; +0,12] | 19,5 / 20,3 |
| 1 đoạn | Lớn, 184 ảnh | 5,00 | 5,04 | +0,04 [−0,01; +0,09] | 26,3 / 26,4 |
| 1 đoạn | Lớn, 130 ảnh iPad | 3,00 | 2,98 | −0,02 [−0,10; +0,05] | 14,4 / 13,5 |
| không đo đoạn nào | Nhỏ, 184 ảnh | 17,53 | 17,58 | +0,06 [−0,09; +0,26] | 65,6 / 65,4 |
| không đo đoạn nào | Nhỏ, 130 ảnh iPad | 8,28 | 8,32 | +0,04 [−0,19; +0,36] | 29,0 / 29,6 |
| không đo đoạn nào | Lớn, 184 ảnh | 14,96 | 15,07 | +0,11 [−0,13; +0,49] | 57,9 / 58,1 |
| không đo đoạn nào | Lớn, 130 ảnh iPad | 7,48 | 7,51 | +0,03 [−0,25; +0,23] | 20,7 / 20,7 |

**Đạt ngưỡng ở cả bốn ô.** Mức tăng lớn nhất khi biết 3 đoạn là 0,04 điểm (bản Nhỏ, ảnh iPad). Khoảng của ô này và của bản Lớn trên 184 ảnh không chứa 0,
nên ở đó có kém đi thật, chỉ là rất ít. Phần 10% tệ nhất của bản Nhỏ trên ảnh iPad tăng 0,5 điểm, phần này không nằm trong quy tắc.
Chỗ lớn nhất trong bảng là bản Lớn khi không đo đoạn nào, +0,11 điểm, và ở đó chưa rõ hơn hay kém.

## 5. Nhanh hơn bao nhiêu

Máy cloud 4 nhân (Xeon 2,1 GHz), đo riêng từng tiến trình, số giữa của 3 (bản Lớn: 2) lần chạy sau một lần chạy nóng. Bộ nhớ là mức cao nhất của cả tiến trình.

| Mô hình | Ảnh | Gốc | Mới | Nhanh hơn | Bộ nhớ gốc | Bộ nhớ mới |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Nhỏ | dọc 3:4 | 2,9 giây | 1,1 giây | 2,60× | 0,84 GB | 0,52 GB |
| Nhỏ | ngang 4:3 | 2,8 giây | 2,1 giây | 1,31× | 0,85 GB | 0,62 GB |
| Nhỏ | ngang 16:9 | 2,7 giây | 2,9 giây | 0,95× | 0,85 GB | 0,81 GB |
| Lớn | dọc 3:4 | 14,2 giây | 7,7 giây | 1,84× | 3,76 GB | 2,29 GB |
| Lớn | ngang 4:3 | 14,4 giây | 11,9 giây | 1,21× | 3,73 GB | 2,58 GB |
| Lớn | ngang 16:9 | 14,1 giây | 15,0 giây | 0,94× | 3,74 GB | 2,97 GB |

- Ảnh 16:9 không có ô trống nào nên không nhanh hơn, còn chậm hơn 5 đến 7%.
- Một phần bộ nhớ tiết kiệm được là nhờ **trả bộ nhớ lại sau mỗi bước** thay vì giữ sẵn cho ảnh sau. Chỉ riêng việc này, bản Nhỏ gốc đã giảm từ 0,85 xuống 0,75 GB.

## 6. Hai bẫy đã gặp

- **Cộng `ln(số ô)` ngay trước softmax tốn thêm cả một bảng mọi-ô-với-mọi-ô.** Ảnh 16:9 vọt từ 0,85 lên 1,6 GB (đo lúc làm, không còn trong tệp kết quả). Viết lại thành một cột thêm vào truy vấn (số 1) và một cột
  thêm vào khóa (`ln(số ô)`): kết quả giống từng bit mà không có bảng thừa.
- **Tệp mới không chứa trọng số.** Nó chỉ nặng khoảng 1 MB và trỏ vào đúng chỗ trong tệp gốc đã tải, nên không phải tải lại 1,65 GB. ONNX Runtime đòi hai tệp nằm cùng thư mục
  và không chấp nhận liên kết tượng trưng.

## 7. Chưa biết

- Mới đo trên một loại CPU, trên Linux. Chưa chạy trên Windows; app có đường lùi về tệp gốc nếu tệp mới không mở được.
- Số của 314 ảnh kiểm tra được chạy trên GPU của Kaggle, còn app chạy trên CPU. So lại trên CPU: 91 ảnh với bản Nhỏ, 2 ảnh với bản Lớn, lệch 0,006%,
  bằng đúng độ thô của cách lưu kết quả.
- Mã trong app viết riêng, không dùng chung với `lean.py`; đã so trên 9 ảnh với bản Nhỏ, kết quả giống từng bit.
- Gộp các ô giống nhau **bên trong** ảnh (ToMe, mục 3 của ghi chú 07) chưa thử trên Metric3D thật.

## Chạy lại

```
python -m phong_3d.lean make FULL.onnx LEAN.onnx
python -m phong_3d.lean predict FULL.onnx LEAN.onnx DATA OUT --photos t6 --ways full weigh4-crop2      # hoặc kernel/lean.py trên Kaggle, rồi unpack
python -m phong_3d.lean agree DATA OUT results-lean.json --photos tune --ways drop weigh2 weigh2-crop2 weigh4 weigh4-crop2
python -m phong_3d.lean choose DATA OUT results-lean.json --photos tune --ways weigh2-crop2 weigh4-crop2
python -m phong_3d.lean score DATA OUT results-lean.json --photos t6 --ways weigh4-crop2
python -m phong_3d.lean speed FULL.onnx LEAN.onnx results-lean.json --ways full weigh4-crop2 [--no-pool]
```
Trong mã, `weigh4` là giữ một ô trong mỗi khối 4 × 4 ô (1/16), `weigh2` là 2 × 2 (1/4), `crop2` là chừa 2 ô viền cho phần sau của mạng, `drop` là bỏ hết ô trống.
