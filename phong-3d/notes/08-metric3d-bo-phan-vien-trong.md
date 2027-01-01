# 08. Metric3D không tốn sức cho phần viền trống quanh ảnh

Đo ngày 01/01/2027. Số liệu nằm trong [`results-lean.json`](../results-lean.json), mã ở [`phong_3d/lean.py`](../phong_3d/lean.py).
[Ghi chú 07](07-vit-token-va-padding-optimization.md) thấy một bộ encoder dựng lại chạy nhanh hơn nhiều khi bỏ phần viền, nhưng chưa thử trên Metric3D thật
và chưa đo sai số độ dài. Ghi chú này trả lời hai câu đó.

## Kết luận ngắn

- **Có, và gần như không mất gì.** Với ảnh dọc, bản Nhỏ chạy 1,3 giây thay vì 2,9 giây, bản Lớn 7,7 giây thay vì 14,2 giây. Ảnh ngang 4:3 nhanh hơn khoảng 1,2 lần.
  Bản Lớn cần 2,3 đến 3,0 GB bộ nhớ thay vì 3,7 GB.
- **Sai số độ dài đổi từ −0,02 đến +0,03 điểm %** khi biết 3 đoạn, trên 314 ảnh kiểm tra; riêng 51 ảnh dọc là 0,00 với bản Nhỏ và +0,01 với bản Lớn.
  Ngưỡng đặt trước là +0,2, nên app dùng cách này.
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

- Với hai cách so ở mục 3, chỗ lệch nặng (trên 30%) chiếm 0,01 đến 0,4% số điểm, và 75 đến 98% trong đó nằm ở 6 hàng điểm ngoài cùng của ảnh.
- Phần sau của mạng (từ ô ra độ sâu) cũng chỉ cần xem ảnh và 2 ô viền quanh ảnh, thay vì cả khung.

## 3. Chọn cách nào

Chỉ hai cách được so về sai số độ dài: giữ 1/16 và giữ 1/4 số ô trống, phần sau của mạng chỉ xem quanh ảnh. Cột là chênh lệch so với bản gốc, điểm %, biết 3 đoạn:

| | giữ 1/16 | giữ 1/4 |
| --- | --- | --- |
| Nhỏ, 46 ảnh bốn nguồn cũ | +0,01 [−0,01; +0,04] | −0,02 [−0,05; +0,02] |
| Nhỏ, 45 ảnh iPad | +0,02 [−0,04; +0,07] | +0,01 [−0,02; +0,03] |
| Lớn, 46 ảnh bốn nguồn cũ | +0,34 [+0,23; +0,48] | +0,04 [−0,02; +0,10] |
| Lớn, 45 ảnh iPad | +0,03 [−0,06; +0,13] | −0,02 [−0,05; +0,01] |

Quy tắc: lấy cách nhanh hơn nếu đầu trên của khoảng 95% không quá 0,1 điểm. Theo đó bản Nhỏ được giữ 1/16, bản Lớn giữ 1/4. Với bản Lớn, quy tắc có trước số liệu;
với bản Nhỏ thì nó được ghi lại cùng lúc với số liệu của ảnh chỉnh thử.

**Sau đó tôi đổi bản Nhỏ sang giữ 1/4, vì đã thấy số của ảnh kiểm tra.** Trong 314 ảnh kiểm tra chỉ có 51 ảnh dọc, mà ảnh dọc mới là chỗ bị bỏ nhiều nhất.
Khi tách riêng, giữ 1/16 làm ảnh dọc kém đi +0,15 [+0,08; +0,24] điểm, còn ảnh ngang −0,01. Số chung +0,04 đã che mất điều đó.
Giữ 1/4 chỉ tốn thêm 0,2 giây. Vì lựa chọn này dựa vào ảnh kiểm tra, số của bản Nhỏ ở mục 4 có thể hơi đẹp hơn thật.

Bản Lớn nhạy hơn hẳn với việc thiếu ô trống; tôi chưa biết vì sao.

## 4. Kết quả trên ảnh kiểm tra

Cách đo giống hệt [`app.json`](../app.json): qua chính máy chủ và mã trang của app, cùng ảnh, cùng các độ dài. Sai số ở giữa, đơn vị %; chênh lệch tính theo cặp,
trong ngoặc vuông là khoảng 95% khi rút lại theo cảnh.

Ngưỡng đặt trước khi thấy số: với 3 đoạn đã biết và biết ống kính, sai số ở giữa tăng **tối đa 0,2 điểm** trên cả hai tập thì mới đưa vào app.

| Biết ống kính | Mô hình | Ảnh | Gốc | Bỏ bớt ô trống | Chênh lệch | 10% tệ nhất, gốc / mới |
| --- | --- | --- | ---: | ---: | --- | --- |
| 3 đoạn đã biết | Nhỏ | 184 ảnh cũ, đều ngang | 4,90 | 4,90 | **0,00** [−0,01; +0,02] | 25,6 / 25,6 |
| 3 đoạn đã biết | Nhỏ | 130 ảnh iPad | 2,85 | 2,85 | **0,00** [−0,02; +0,01] | 14,7 / 14,7 |
| 3 đoạn đã biết | Nhỏ | trong đó 51 ảnh dọc | 3,06 | 3,06 | 0,00 [−0,03; +0,02] | 17,4 / 17,3 |
| 3 đoạn đã biết | Nhỏ | trong đó 79 ảnh ngang | 2,74 | 2,73 | −0,01 [−0,02; +0,01] | 12,9 / 12,8 |
| 3 đoạn đã biết | Lớn | 184 ảnh cũ, đều ngang | 3,83 | 3,86 | **+0,03** [+0,01; +0,06] | 19,6 / 19,8 |
| 3 đoạn đã biết | Lớn | 130 ảnh iPad | 2,37 | 2,35 | **−0,02** [−0,05; +0,01] | 10,9 / 10,5 |
| 3 đoạn đã biết | Lớn | trong đó 51 ảnh dọc | 2,25 | 2,26 | +0,01 [−0,05; +0,06] | 11,5 / 11,1 |
| 3 đoạn đã biết | Lớn | trong đó 79 ảnh ngang | 2,44 | 2,40 | −0,04 [−0,07; −0,01] | 10,6 / 10,1 |
| 1 đoạn | Nhỏ | 184 ảnh cũ, đều ngang | 6,40 | 6,41 | +0,01 [−0,03; +0,04] | 34,4 / 34,5 |
| 1 đoạn | Nhỏ | 130 ảnh iPad | 3,82 | 3,81 | −0,02 [−0,05; +0,02] | 19,5 / 19,4 |
| 1 đoạn | Nhỏ | trong đó 51 ảnh dọc | 4,21 | 4,20 | −0,01 [−0,10; +0,05] | 22,4 / 22,3 |
| 1 đoạn | Nhỏ | trong đó 79 ảnh ngang | 3,61 | 3,60 | −0,01 [−0,06; +0,01] | 17,5 / 17,4 |
| 1 đoạn | Lớn | 184 ảnh cũ, đều ngang | 5,00 | 5,04 | +0,04 [−0,01; +0,09] | 26,3 / 26,4 |
| 1 đoạn | Lớn | 130 ảnh iPad | 3,00 | 2,98 | −0,02 [−0,10; +0,05] | 14,4 / 13,5 |
| 1 đoạn | Lớn | trong đó 51 ảnh dọc | 2,92 | 2,93 | +0,01 [−0,11; +0,14] | 15,9 / 15,2 |
| 1 đoạn | Lớn | trong đó 79 ảnh ngang | 3,05 | 3,00 | −0,05 [−0,13; +0,03] | 13,7 / 12,6 |
| không đo đoạn nào | Nhỏ | 184 ảnh cũ, đều ngang | 17,53 | 17,60 | +0,07 [−0,04; +0,15] | 65,6 / 65,5 |
| không đo đoạn nào | Nhỏ | 130 ảnh iPad | 8,28 | 8,18 | −0,09 [−0,27; +0,07] | 29,0 / 29,0 |
| không đo đoạn nào | Nhỏ | trong đó 51 ảnh dọc | 7,99 | 7,77 | −0,21 [−0,63; +0,04] | 30,5 / 30,4 |
| không đo đoạn nào | Nhỏ | trong đó 79 ảnh ngang | 8,58 | 8,66 | +0,08 [−0,07; +0,16] | 27,8 / 27,9 |
| không đo đoạn nào | Lớn | 184 ảnh cũ, đều ngang | 14,96 | 15,07 | +0,11 [−0,13; +0,49] | 57,9 / 58,1 |
| không đo đoạn nào | Lớn | 130 ảnh iPad | 7,48 | 7,51 | +0,03 [−0,25; +0,23] | 20,7 / 20,7 |
| không đo đoạn nào | Lớn | trong đó 51 ảnh dọc | 6,89 | 7,21 | +0,33 [−0,06; +0,56] | 22,1 / 22,6 |
| không đo đoạn nào | Lớn | trong đó 79 ảnh ngang | 7,97 | 7,76 | −0,21 [−0,49; +0,09] | 19,7 / 19,5 |

**Đạt ngưỡng ở cả bốn ô.** Khi biết 3 đoạn, bản Nhỏ không đổi, kể cả riêng ảnh dọc. Bản Lớn kém đi 0,03 điểm trên 184 ảnh cũ; khoảng đó không chứa 0 nên là thật, chỉ là rất ít.
Chỗ lớn nhất trong bảng là bản Lớn với ảnh dọc khi không đo đoạn nào, +0,33 điểm, và ở đó chưa rõ hơn hay kém.

## 5. Nhanh hơn bao nhiêu

Máy cloud 4 nhân (Xeon 2,1 GHz), đo riêng từng tiến trình, số giữa của 3 (bản Lớn: 2) lần chạy sau một lần chạy nóng. Bộ nhớ là mức cao nhất của cả tiến trình.

| Mô hình | Ảnh | Gốc | Mới | Nhanh hơn | Bộ nhớ gốc | Bộ nhớ gốc, có trả lại | Bộ nhớ mới |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nhỏ | dọc 3:4 | 2,9 giây | 1,3 giây | 2,19× | 0,84 GB | 0,75 GB | 0,52 GB |
| Nhỏ | ngang 4:3 | 2,8 giây | 2,2 giây | 1,26× | 0,85 GB | 0,75 GB | 0,63 GB |
| Nhỏ | ngang 16:9 | 2,7 giây | 2,9 giây | 0,96× | 0,85 GB | 0,76 GB | 0,81 GB |
| Lớn | dọc 3:4 | 14,2 giây | 7,7 giây | 1,84× | 3,76 GB | 3,62 GB | 2,29 GB |
| Lớn | ngang 4:3 | 14,4 giây | 11,9 giây | 1,21× | 3,73 GB | 3,62 GB | 2,58 GB |
| Lớn | ngang 16:9 | 14,1 giây | 15,0 giây | 0,94× | 3,74 GB | 3,66 GB | 2,97 GB |

- Ảnh 16:9 không có ô trống nào nên không nhanh hơn, còn chậm hơn 4 đến 7%.
- Bộ nhớ giảm nhờ ba thứ: bảng mọi-ô-với-mọi-ô nhỏ đi; **trả bộ nhớ lại sau mỗi bước** thay vì giữ sẵn cho ảnh sau (cột "có trả lại", khoảng 0,1 GB);
  và với bản Lớn còn khoảng 0,6 đến 0,7 GB nữa ngay cả ở ảnh 16:9, nơi không bỏ ô nào. Phần cuối này tôi đoán là do trọng số được đọc thẳng từ tệp gốc.

## 6. Hai bẫy đã gặp

- **Cộng `ln(số ô)` ngay trước softmax tốn thêm cả một bảng mọi-ô-với-mọi-ô.** Ảnh 16:9 vọt từ 0,85 lên 1,6 GB (đo lúc làm, không còn trong tệp kết quả). Viết lại thành một cột thêm vào truy vấn (số 1) và một cột
  thêm vào khóa (`ln(số ô)`): kết quả giống từng bit mà không có bảng thừa.
- **Tệp mới không chứa trọng số.** Nó chỉ nặng khoảng 1 MB và trỏ vào đúng chỗ trong tệp gốc đã tải, nên không phải tải lại 1,65 GB. ONNX Runtime đòi hai tệp nằm cùng thư mục
  và không chấp nhận liên kết tượng trưng.

## 7. Chưa biết

- Mới đo trên một loại CPU, trên Linux. Chưa chạy trên Windows; app có đường lùi về tệp gốc nếu tệp mới không mở được.
- Ảnh trống dưới 1/10 khung (như 16:10, trống khoảng 5%) thì để nguyên cả khung: bỏ bớt chẳng nhanh hơn mà độ sâu lệch tới 1,6% trên một ảnh thử.
  Không ảnh nào ở mục 3 và 4 thuộc loại này; gần nhất là 25 ảnh ETH3D, trống 11,8%.
- Ảnh dọc rất hẹp (9:16) mới thử một ảnh.
- Lần chạy bản Lớn trên Kaggle dùng bản `lean.py` trước khi sửa bẫy thứ nhất ở mục 6. Hai bản cho cùng kết quả trên các ảnh đã so.
- Số của 314 ảnh kiểm tra được chạy trên GPU của Kaggle, còn app chạy trên CPU. So lại trên CPU: 91 ảnh với bản Nhỏ, 2 ảnh với bản Lớn, lệch 0,006%,
  bằng đúng độ thô của cách lưu kết quả.
- Mã trong app viết riêng, không dùng chung với `lean.py`; đã so các đầu vào của mạng trên hơn 800 cỡ ảnh, giống hệt nhau.
- Gộp các ô giống nhau **bên trong** ảnh (ToMe, mục 3 của ghi chú 07) chưa thử trên Metric3D thật.

## Chạy lại

`FULL` là tệp đã tải, `LEAN` phải nằm cùng thư mục. Với mỗi `NAME` là `small` và `large`:

```
python -m phong_3d.lean make FULL LEAN --every 2
python kernel/build.py lean FOLDER owner/slug [small] from=owner/phong-3d-photos        # chạy trên Kaggle, rồi lấy về:
python -m phong_3d.lean unpack NAME-lean.zip OUT
python -m phong_3d.lean predict FULL LEAN DATA OUT --photos tune --every 8 --ways drop            # chỉ bản Nhỏ, trên CPU; tương tự với tablet-tune --every 3
# PHOTOS là tune rồi tablet-tune
python -m phong_3d.lean agree DATA OUT results-lean.json --name NAME --photos PHOTOS --ways [drop] weigh2 weigh2-crop2 weigh4 weigh4-crop2
python -m phong_3d.lean choose DATA OUT results-lean.json --name NAME --photos PHOTOS --ways weigh2-crop2 weigh4-crop2
# PHOTOS là t6 rồi tablet-test; bản Nhỏ thêm weigh4-crop2
python -m phong_3d.lean score DATA OUT results-lean.json --name NAME --photos PHOTOS --ways weigh2-crop2
# --runs 3 với bản Nhỏ, 2 với bản Lớn; rồi chạy lại với --no-pool
python -m phong_3d.lean speed FULL LEAN results-lean.json --name NAME --ways full weigh2-crop2 weigh4-crop2 --runs 3
```
Trong mã, `weigh4` là giữ một ô trong mỗi khối 4 × 4 ô (1/16), `weigh2` là 2 × 2 (1/4), `crop2` là chừa 2 ô viền cho phần sau của mạng, `drop` là bỏ hết ô trống.
