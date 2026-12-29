# 06. So sánh các model 3D mới, tiêu cự khi mất EXIF, và nhiều ảnh một phòng

Số đo ngày 29–30/12/2026. Tất cả nằm trong [`results-others.json`](../results-others.json) và [`results-glass.json`](../results-glass.json).
Trừ chỗ ghi khác, số là sai số tương đối của độ dài trong phòng, đơn vị %, càng thấp càng tốt. "med" là trung vị, "P90" là đuôi xấu.
Khoảng trong ngoặc vuông là khoảng 95% khi rút lại theo cảnh (riêng mục 5 rút lại theo ảnh). Khoảng chứa 0 nghĩa là **chưa rõ** hơn hay kém.

## Kết luận ngắn

- **Một ảnh, biết 3 đoạn:** trên 184 ảnh `t6`, Pi3 và MoGe-2/3 có trung vị thấp hơn Metric3D Large khoảng nửa điểm, còn P90 chưa rõ. Cả ba đều **cấm dùng thương mại**.
  Khi biết 3 đoạn, không model nào được phép thương mại hơn Metric3D Large trên `t6`.
- **Một ảnh, không đo đoạn nào:** ở đây có lợi rõ cho bản dùng được thương mại. Trên `t6`, DA3-Metric 504 (Apache 2.0) sai 8.38 / 28.69,
  Metric3D Large sai 14.85 / 57.53 (med / P90). Đáng cân nhắc cho lúc người dùng chưa đo gì.
- **Mất EXIF:** AnyCalib (Apache 2.0) giúp nhiều trên `t6` (ống kính đa dạng), nhưng trên ảnh iPad thì **không hơn** phép đoán ống kính điện thoại thường.
- **Nhiều ảnh:** trên ảnh iPad, DA3-Base, DA3-Large và Pi3 xem mọi ảnh một lượt có sai số độ dài thấp hơn `join.py` rõ rệt (DA3-Small thì chưa rõ).
  Nhưng các model này đã học từ ARKitScenes, đúng nguồn của ảnh iPad. Trên ETH3D (không học), DA3-Base **không còn hơn**; DA3-Large (cấm thương mại) vẫn hơn về **độ dài** ở trung vị.
- **Nhưng chỗ đứng máy ảnh của model mới hay sai hơn `join.py` trên ETH3D:** trên cùng ảnh, quay sai quá 10° ở 9.6% ảnh với DA3-Large và 16.8% với DA3-Base,
  còn `join.py` là 0.0%. Điểm độ dài không xét chỗ đứng, nên một phòng ghép có thể đo đúng mà vẫn xoay lệch.
- **Chưa đủ lý do thay `join.py` hay bản Large.** Việc đáng làm tiếp là đo trên ảnh điện thoại thật.

## 1. Đo trên gì

| Tập | Số ảnh | Nguồn | Model mới có học từ nguồn này? |
| --- | ---: | --- | --- |
| `t6` | 184 | iBims-1, NYUv2, DIODE, ETH3D | Các bài báo DA3, MoGe, Pi3 dùng chúng để chấm |
| iPad `tablet-test` | 130 | ARKitScenes | **Có**: DA3, MoGe, MoGe-2, Pi3 liệt kê ARKitScenes trong dữ liệu train |
| Chuỗi iPad `walk-test` | 136 ảnh, 16 phòng | ARKitScenes | **Có**, như trên |
| Chuỗi ETH3D | 147 ảnh, 15 chuỗi | ETH3D | Không thấy trong danh sách train của DA3 và Pi3 |

Metric3D không liệt kê ARKitScenes. Vì vậy **cột iPad thiên vị cho model mới**; `t6` và ETH3D đáng tin hơn để so.

Một ảnh được chấm với tiêu cự theo EXIF (giả lập), biết 3 đoạn đo thật, rồi nắn hình bằng góc vuông (`right angles, bend`).
Mốc Metric3D chạy lại trên CPU khớp số cũ trong [`improved.json`](../improved.json), lệch không quá 0,04 điểm.

## 2. Một ảnh

| Model | Thương mại | `t6` med / P90 | `t6` median so với Large | iPad med / P90 | iPad median so với Large |
| --- | --- | ---: | ---: | ---: | ---: |
| Pi3 | cấm thương mại | 3.15 / 17.90 | −0.61 [−0.85, −0.36] | 1.62 / 7.29 | −0.68 [−0.87, −0.50] |
| MoGe-2 L | cấm thương mại | 3.27 / 18.65 | −0.50 [−0.72, −0.28] | 1.49 / 6.32 | −0.80 [−0.98, −0.64] |
| MoGe-3 L (không tinh chỉnh) | cấm thương mại | 3.33 / 19.01 | −0.43 [−0.63, −0.23] | 1.50 / 6.46 | −0.80 [−0.96, −0.65] |
| Metric3D v2 Large (mốc) | dùng được | 3.76 / 18.57 |  | 2.30 / 10.31 |  |
| DA3-Metric 756 | dùng được | 3.98 / 20.17 | +0.22 [+0.01, +0.44] | 2.42 / 10.31 | +0.12 [−0.08, +0.34] |
| DA3-Large 756 | cấm thương mại | 4.02 / 24.28 | +0.25 [−0.03, +0.51] | 1.67 / 8.07 | −0.62 [−0.84, −0.42] |
| DA3-Metric 504 | dùng được | 4.06 / 21.17 | +0.30 [+0.10, +0.51] | 2.45 / 10.96 | +0.15 [−0.05, +0.38] |
| DA3-Metric 1008 | dùng được | 4.16 / 20.53 | +0.40 [+0.22, +0.59] | 2.64 / 10.83 | +0.34 [+0.14, +0.58] |
| DA3-Large 504 | cấm thương mại | 4.33 / 25.31 | +0.57 [+0.30, +0.82] | 1.79 / 8.55 | −0.51 [−0.72, −0.31] |
| Metric3D v2 Small | dùng được | 4.85 / 24.85 | +1.09 [+0.79, +1.42] | 2.82 / 14.39 | +0.53 [+0.19, +0.90] |
| DA3-Base | dùng được | 5.14 / 29.83 | +1.37 [+1.04, +1.72] | 2.31 / 11.06 | +0.01 [−0.25, +0.30] |
| MapAnything (apache) | dùng được | 5.44 / 24.43 | +1.68 [+1.41, +1.95] | 3.64 / 13.80 | +1.34 [+0.93, +1.76] |
| DA3-Small | dùng được | 7.32 / 37.12 | +3.56 [+3.14, +3.96] | 3.38 / 16.25 | +1.08 [+0.68, +1.53] |
| DA3-Mono 504 | dùng được | 7.54 / 30.80 | +3.78 [+3.39, +4.15] | 4.49 / 18.12 | +2.20 [+1.76, +2.67] |
| DA3-Mono 756 | dùng được | 8.32 / 32.50 | +4.55 [+4.10, +5.07] | 4.94 / 19.72 | +2.64 [+2.13, +3.23] |

**MoGe-3 ở đây chưa phải bản đầy đủ:** bước tinh chỉnh chi tiết của nó cần một thư viện phải tự build cho GPU, nên đã tắt (`refine_steps=0`, mặc định là 3).
Vì vậy đừng đọc thành "MoGe-3 không hơn MoGe-2".

Đọc bảng:

- Cột "so với Large" âm là tốt hơn Large, tính trên từng cặp ảnh giống nhau.
- Đã thử nhiều model và nhiều cỡ ảnh trên cùng tập chấm rồi mới chọn cái đầu bảng, nên khoảng chênh nhỏ có phần lạc quan.
- DA3-Metric gần bằng Large, hơi kém hơn trên `t6`. DA3-Base ngang Large trên iPad nhưng kém trên `t6`.
- DA3-Mono và DA3-Small kém hẳn. Ảnh lớn hơn (756, 1008) gần như không giúp DA3-Metric.

### Không đo đoạn nào (chỉ model tự cho mét, ống kính theo EXIF)

| Model | `t6` med / P90 | iPad med / P90 |
| --- | ---: | ---: |
| MoGe-3 không tinh chỉnh (NC) | 7.42 / 27.36 | 3.86 / 13.25 |
| MoGe-2 (NC) | 7.51 / 26.44 | 4.10 / 13.14 |
| DA3-Metric 504 | 8.38 / 28.69 | 5.71 / 17.89 |
| DA3-Metric 756 | 8.35 / 28.14 | 5.68 / 17.40 |
| DA3-Metric 1008 | 8.43 / 28.57 | 6.75 / 17.58 |
| Metric3D Large | 14.85 / 57.53 | 8.11 / 20.77 |
| Metric3D Small | 18.43 / 66.75 | 8.55 / 28.08 |
| MapAnything | 18.50 / 39.47 | 19.99 / 34.38 |

Không đo gì thì MoGe có trung vị thấp nhất, DA3-Metric đứng sau và **được phép thương mại**: khác hẳn Metric3D trên `t6` (nơi Metric3D lệch cỡ phòng nhiều).

## 3. Mất EXIF: AnyCalib và GeoCalib

Cùng độ sâu Metric3D Large, chỉ đổi nguồn tiêu cự; biết 3 đoạn, không nắn hình. Cột "sai tiêu cự" là sai số của tiêu cự, không phải của độ dài.

| Nguồn tiêu cự | `t6`: sai tiêu cự med / P90 | `t6`: sai độ dài med / P90 | iPad: sai tiêu cự med / P90 | iPad: sai độ dài med / P90 |
| --- | ---: | ---: | ---: | ---: |
| EXIF (khi còn) | 0.72 / 1.14 | 3.87 / 18.69 | 0.64 / 1.14 | 2.65 / 10.90 |
| AnyCalib | 6.31 / 16.00 | 4.27 / 19.92 | 5.62 / 15.37 | 2.98 / 11.89 |
| GeoCalib | 9.32 / 26.62 | 4.84 / 20.92 | 10.66 / 34.40 | 3.43 / 14.46 |
| DA3-Large (NC) | 7.99 / 32.13 | 4.88 / 21.30 | 0.84 / 2.07 | 2.69 / 10.99 |
| MoGe-2 (NC) | 7.23 / 23.08 | 4.86 / 21.46 | 3.76 / 8.43 | 2.85 / 11.40 |
| MoGe-3 không tinh chỉnh (NC) | 9.02 / 24.07 | 4.97 / 21.49 | 5.27 / 9.55 | 2.96 / 11.85 |
| Pi3 (NC) | 8.95 / 26.46 | 4.80 / 21.81 | 7.37 / 24.33 | 3.31 / 13.43 |
| MapAnything | 32.63 / 50.52 | 8.75 / 34.53 | 39.30 / 49.19 | 7.55 / 27.46 |
| Đoán ống kính điện thoại thường | 36.07 / 39.57 | 6.80 / 26.73 | 6.30 / 6.72 | 3.01 / 11.95 |
| Đoán cố định của app | 30.27 / 45.62 | 6.21 / 26.26 | 8.36 / 44.56 | 4.12 / 18.46 |

So AnyCalib với phép đoán "điện thoại thường", từng cặp ảnh:

| Tập | median | P90 |
| --- | ---: | ---: |
| `t6` | −2.53 [−2.89, −2.18] | −6.81 [−7.74, −5.94] |
| iPad | −0.02 [−0.19, +0.18] | −0.06 [−0.55, +0.52] |

- Ảnh `t6` phần lớn không chụp bằng điện thoại, nên phép đoán ở đó sai rất xa và AnyCalib được lợi nhiều hơn thực tế.
- Ống kính iPad gần với ống kính được đoán, nên ở iPad AnyCalib không thêm gì, còn GeoCalib kém hơn phép đoán.
- Chưa đo trên ảnh điện thoại thật đã mất EXIF (ảnh gửi qua Zalo, Messenger). Đó là phép đo quyết định có thêm AnyCalib hay không.

## 4. Nhiều ảnh một phòng

`join.py` ghép bằng điểm chung rồi dùng độ sâu từng ảnh. DA3 và Pi3 nhận mọi ảnh một lượt và tự ra độ sâu cùng một cỡ.
Đo một đoạn ở ảnh này rồi tính độ dài ở ảnh khác là cột "ảnh khác".

### 4.1 Ảnh iPad (model mới đã học nguồn này)

| Cách làm | Ảnh tính được | Biết 3 đoạn ở ảnh khác: med / P90 | Biết 3 đoạn ngay trong ảnh: med / P90 | Máy ảnh quay sai: trung vị | Sai quá 10° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metric3D Small + join.py | 111 / 136 | 3.70 / 13.68 | 3.01 / 12.57 | 0.54° | 0.0% |
| Metric3D Large + join.py | 111 / 136 | 3.17 / 10.42 | 2.81 / 9.97 | 0.43° | 1.2% |
| da3-metric + join.py | 111 / 136 | 3.28 / 12.25 | 2.67 / 11.07 | 0.52° | 2.4% |
| da3-base một lượt (mọi ảnh) | 136 / 136 | 2.64 / 12.19 | 1.88 / 7.96 | 1.82° | 1.7% |
| da3-base một lượt (cùng ảnh với join.py) | 111 / 136 | 2.00 / 7.52 | 1.78 / 7.36 | 0.61° | 1.2% |
| da3-large một lượt (mọi ảnh) | 136 / 136 | 1.96 / 8.66 | 1.49 / 6.34 | 1.11° | 5.8% |
| da3-large một lượt (cùng ảnh với join.py) | 111 / 136 | 1.49 / 6.09 | 1.37 / 5.70 | 0.45° | 0.0% |
| da3-small một lượt (mọi ảnh) | 136 / 136 | 4.14 / 16.15 | 2.94 / 12.18 | 2.12° | 13.3% |
| da3-small một lượt (cùng ảnh với join.py) | 111 / 136 | 2.98 / 11.33 | 2.69 / 11.33 | 0.99° | 2.4% |
| pi3 một lượt (mọi ảnh) | 136 / 136 | 2.32 / 7.93 | 1.60 / 5.92 | 1.18° | 0.0% |
| pi3 một lượt (cùng ảnh với join.py) | 111 / 136 | 1.85 / 6.13 | 1.53 / 5.71 | 0.44° | 0.0% |

| So với Metric3D Large + `join.py`, cùng ảnh | median | P90 |
| --- | ---: | ---: |
| da3-base | −1.17 [−1.69, −0.59] | −2.90 [−4.41, −0.51] |
| da3-large | −1.68 [−2.16, −1.21] | −4.33 [−6.01, −2.44] |
| da3-small | −0.20 [−0.83, +0.56] | +0.91 [−1.29, +3.17] |
| pi3 | −1.32 [−1.68, −0.93] | −4.29 [−5.47, −2.92] |

Để mỗi ảnh một mình (Metric3D Large) thì sai 4.93 / 16.60.

### 4.2 ETH3D (phép thử sạch hơn)

| Cách làm | Ảnh tính được | Biết 3 đoạn ở ảnh khác: med / P90 | Biết 3 đoạn ngay trong ảnh: med / P90 | Máy ảnh quay sai: trung vị | Sai quá 10° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metric3D Small + join.py | 143 / 147 | 6.20 / 20.97 | 4.43 / 18.06 | 0.43° | 0.0% |
| Metric3D Large + join.py | 144 / 147 | 3.86 / 13.37 | 3.02 / 12.61 | 0.42° | 0.0% |
| da3-metric + join.py | 143 / 147 | 4.54 / 14.70 | 3.36 / 13.28 | 0.47° | 0.0% |
| da3-base một lượt (mọi ảnh) | 147 / 147 | 4.06 / 18.73 | 3.04 / 13.96 | 2.13° | 25.8% |
| da3-base một lượt (cùng ảnh với join.py) | 144 / 147 | 3.83 / 15.33 | 3.04 / 14.00 | 1.72° | 16.8% |
| da3-large một lượt (mọi ảnh) | 147 / 147 | 2.75 / 14.50 | 2.06 / 9.57 | 0.92° | 15.9% |
| da3-large một lượt (cùng ảnh với join.py) | 144 / 147 | 2.50 / 11.30 | 2.05 / 9.57 | 0.73° | 9.6% |

| So với Metric3D Large + `join.py`, cùng ảnh | median | P90 |
| --- | ---: | ---: |
| da3-base | −0.03 [−0.64, +0.54] | +1.95 [−0.11, +4.48] |
| da3-large | −1.37 [−2.34, −0.44] | −2.07 [−5.51, +1.61] |

Để mỗi ảnh một mình (Metric3D Large) thì sai 6.49 / 19.56.

- DA3 trên ETH3D chạy trên CPU với cùng mã và cùng trọng số; Pi3 hết bộ nhớ (16 GB) nên **chưa có số ETH3D**.
- ETH3D chỉ có 7 cảnh nên khoảng tin cậy rộng.
- "Máy ảnh quay sai" đo so với ảnh đầu của mỗi nhóm, nên một ảnh đầu tệ có thể kéo tỉ lệ "quá 10°" lên.
- `join.py` không ghép được mọi ảnh; DA3 và Pi3 luôn trả lời cho mọi ảnh, kể cả khi đoán sai chỗ đứng.

## 5. Mạng tìm kính

33 ảnh dựng bằng máy tính, chưa dùng để train. Số là tỉ lệ điểm trên kính còn bị nhìn xuyên, sau khi đặt lại tấm kính.

| Cách tìm kính | Nhìn xuyên |
| --- | ---: |
| Không sửa | 57.2% |
| CLIPSeg | 42.4% |
| Mạng học ảnh dựng | 39.6% |
| Mạng học thêm ảnh thật (dữ liệu phi thương mại) | 35.9% |
| Người chỉ đúng chỗ kính | 33.7% |

Mạng tốt nhất so với CLIPSeg: −6.45 [−15.19, +2.47] điểm. Khoảng này chứa 0, nên 33 ảnh **chưa đủ để chắc**. Chưa đo trên ảnh kính thật.

## 6. Giấy phép (đọc ngày 30/12/2026)

| Model | Trọng số | Dùng thương mại |
| --- | --- | --- |
| Metric3D v2 | BSD-2 cho code, tệp ONNX ghi CC0 | Được |
| DA3 Small, Base, Metric, Mono | Apache 2.0 | Được |
| DA3 Large, Large-1.1 | CC BY-NC 4.0 theo README của tác giả (thẻ Hugging Face lại ghi Apache; lấy theo cái chặt hơn) | Không |
| Pi3 | CC BY-NC 4.0 theo README (thẻ Hugging Face ghi BSD) | Không |
| MoGe-2, MoGe-3 | CC BY-NC-SA 4.0 | Không |
| MapAnything (bản apache) | Apache 2.0 | Được |
| AnyCalib | Apache 2.0 | Được |
| GeoCalib | CC BY 4.0 | Được, phải ghi công |

## 7. Chạy lại

```bash
bash phong-3d/kernel/run_kaggle.sh push photos          # CPU, ra photos.zip
bash phong-3d/kernel/run_kaggle.sh push others-full     # GPU, khoảng 1 giờ, ra một .zip mỗi model
bash phong-3d/kernel/run_kaggle.sh push glass-full      # GPU, khoảng 1 giờ, ra hai .onnx
```

Trong thư mục `phong-3d`, `DATA` là `photos.zip` đã giải nén, cộng `DATA/eth3d_poses/` và `DATA/glass/validation-0.parquet`:

```bash
python -m phong_3d.predict metric3d DATA OUT                          # mốc (tương tự với large-base, --tablet, --glass)
python -m phong_3d.others da3-base DATA ETH/da3-base.zip --sets none --together ETH3D   # cần torch và mã DA3
rm -rf OUT/rows                                                       # bắt buộc khi có câu trả lời mới, nếu không điểm cũ bị dùng lại
python -m phong_3d.score_others DATA OUT ZIPS results-others.json ETH
python -m phong_3d.glass_check DATA OUT results-glass.json glass-made.onnx glass-made-photos.onnx
```
