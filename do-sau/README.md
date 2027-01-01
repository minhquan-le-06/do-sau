# Độ Sâu

App xem chiều sâu của một bức ảnh bằng Depth Anything V2, chạy hoàn toàn trên CPU. Thả ảnh vào, bạn có:

- **Bản đồ**: tô màu theo độ gần xa, có đường đồng mức như hải đồ. Rê chuột để đọc số.
- **Xóa phông**: bấm vào chỗ muốn rõ nét, phần còn lại mờ dần như chụp bằng ống kính khẩu lớn.
- **Tách nền**: bấm vào một vật, app tự tìm chỗ nó tách khỏi phía sau và cắt ra. Chỗ nào cắt sai thì quét cọ để sửa. Lưu thành PNG trong suốt, hoặc đặt lên nền màu hay ảnh khác.
- **Ảnh 3D**: nghiêng bức ảnh để thấy vật gần và vật xa tách ra. Lưu được cả video lặp. Có thêm ảnh cho **kính đỏ-lam** và **kính VR**.
- **Nghịch**: thả đồ chơi vào trong ảnh. Vật gần che đồ ở sau, bật nhiều trò cùng lúc được.
- **Phòng**: đo khoảng cách bằng mét trong ảnh chụp phòng, rồi xoay căn phòng trong không gian. Chỉ có khi mở app trên máy.

Có cả [bản cho Android](../do-sau-android/README.md), chạy ngay trên điện thoại.

| Trò | Làm gì trên ảnh |
| --- | --- |
| Đèn | đưa chuột để rọi, bấm để treo thêm đèn màu, lăn chuột đẩy đèn ra sau vật; vật có bóng đổ |
| Nước | bấm vào đâu, nước dâng tới đó. Có hai kiểu: dâng từ mặt đất và phản chiếu, hoặc ngập ngang ống kính |
| Sương | bấm vào chỗ sương bắt đầu, càng xa càng chìm |
| Tuyết, mưa | rơi sau lưng vật gần, tuyết đọng và mưa để lại vũng. Kéo ngang để đổi gió |
| Chữ | gõ chữ, kéo đi, lăn chuột để giấu ra sau hoặc đưa lên trước |
| Sóng âm | bấm để phát một vòng sóng chạy theo hình khối |

Nút **Bốc thăm** trộn ngẫu nhiên vài trò. Lưu được ảnh cỡ gốc hoặc video 6 giây.
Thay cho chuột: Tab tới bức ảnh, rồi dùng phím mũi tên, Enter, Page Up và Page Down.

![Chữ nằm sau miệng tách cà phê, đèn rọi từ hai phía](nghich.jpg)

### Tách nền

1. Mở tab **Tách nền** rồi bấm vào vật muốn giữ. Với đồ nằm trên sàn hay mặt bàn, app bỏ luôn phần sàn.
2. Còn dính vật phía sau, hoặc bị mất một phần: kéo **vạch hồng** trên thước để cắt gần hơn hay xa hơn.
3. Có vật chắn phía trước thì tăng **Bỏ bớt phía trước**. Muốn giữ mọi thứ trong khoảng đó thì bỏ dấu ở **Chỉ giữ vật được bấm**.
4. Vẫn còn chỗ sai thì sửa bằng tay: chọn **Tô thêm** hay **Xóa bớt** rồi quét lên ảnh, ảnh gốc hiện mờ ở dưới để nhìn theo. **Bỏ nét cuối** hoặc Ctrl+Z để quay lại.
   Kéo thước hay đổi mức chi tiết thì các nét vẫn còn; bấm **chọn vật khác** thì bắt đầu lại từ đầu.
5. Chọn **Nền mới** rồi lưu. Ảnh lưu ra đúng cỡ ảnh app đang giữ, màu nền cũ ở mép vật đã được gỡ bớt.

### Ảnh 3D qua kính

| Cách xem | Cần gì | Lưu ra |
| --- | --- | --- |
| Kính đỏ-lam | kính giấy đỏ-lam, miếng đỏ ở mắt trái; xem ngay trên màn hình | một ảnh, màu hơi nhạt đi |
| Kính VR | điện thoại đặt trong kính VR loại giấy | hai ảnh cạnh nhau, mỗi mắt một ảnh |

Thấy mỏi mắt thì giảm **Độ nổi**.

### Đo phòng

![Căn phòng dựng lại từ một ảnh, nhìn chéo từ trên, với hai đường đo](phong.jpg)

1. Mở ảnh chụp phòng, vào tab **Phòng**. Lần đầu app hỏi bạn muốn tải mô hình nào, chưa bấm thì chưa tải gì.
2. Kéo từ điểm này sang điểm kia trên ảnh, hoặc bấm hai lần, để đo. Kéo hai chấm tròn để chỉnh lại, có kính lúp đi kèm.
3. Biết độ dài thật của đường nào thì gõ vào ô **số thật** (gõ `2,43`, `2m43` hay `243 cm` đều được). Các số khác tự chỉnh theo.
4. **Phòng 3D** để xoay, lại gần, hoặc nhìn từ trên xuống như mặt bằng, mỗi ô trên sàn rộng 1 m.

Lưu được ảnh có số đo (PNG) và căn phòng (GLB, đơn vị là mét, mở bằng Blender hay phần mềm xem GLB khác).

Để số đo sát nhất:

- Mở **tệp gốc** từ điện thoại. Ảnh gửi qua Zalo hay Messenger đã mất thông tin ống kính, app phải đoán và sẽ báo cho bạn biết. Biết tiêu cự thì gõ vào ô **Ống kính**.
- Đo thật ba đoạn **dài** rồi nhập vào. Không nhập gì thì cả căn phòng có thể to hoặc nhỏ hơn thật khá nhiều.

| Sai số ở giữa (một nửa số lần đo lệch ít hơn) | không nhập số nào | 1 số thật | 2 số | 3 số |
| --- | --- | --- | --- | --- |
| Nhỏ, biết ống kính | 17,6% / 8,2% | 6,4% / 3,8% | 5,8% / 3,2% | 4,9% / 2,9% |
| Nhỏ, phải đoán ống kính | 17,9% / 8,2% | 8,8% / 4,0% | 7,8% / 3,3% | 6,7% / 3,0% |
| Lớn, biết ống kính | 15,1% / 7,5% | 5,0% / 3,0% | 4,5% / 2,6% | 3,9% / 2,4% |
| Lớn, phải đoán ống kính | 15,3% / 7,5% | 7,9% / 3,2% | 7,0% / 2,8% | 6,1% / 2,5% |

Số trước là trên 184 ảnh phòng từ bốn bộ dữ liệu, số sau là trên 130 ảnh iPad của 34 phòng khác. Độ dài thật ở đây lấy từ máy quét, bấm đúng điểm;
ngoài đời còn thêm phần bấm lệch.

| Mô hình | Tải | Ảnh dọc 3:4 | Ảnh ngang 4:3 | Ảnh ngang 16:9 | Bộ nhớ lúc chạy |
| --- | --- | --- | --- | --- | --- |
| Nhỏ | 151 MB | 1,3 giây (trước là 2,9) | 2,2 giây (2,8) | 2,9 giây (2,7) | 0,5 đến 0,8 GB |
| Lớn | 1,65 GB | 7,7 giây (trước là 14,2) | 11,9 giây (14,4) | 15,0 giây (14,1) | 2,3 đến 3,0 GB (trước là 3,8) |

Thời gian đo trên máy cloud 4 nhân. Mô hình đo phòng nhận ảnh trong một khung ngang cố định. App không bắt nó xem kỹ phần khung trống quanh ảnh,
nên ảnh dọc chạy nhanh gần gấp đôi trở lên. Sai số độ dài vì thế đổi không quá 0,03 điểm % khi biết 3 số
(cách làm và số đo: ghi chú 08 trong `phong-3d/notes`, có từ PR 6).

Mỗi lúc chỉ một mô hình đo phòng nằm trong bộ nhớ. Đổi ống kính hay nhập số thật thì không phải chạy lại mô hình.

Mọi kiểu xem đều lưu được thành tệp. Ảnh không rời khỏi máy bạn.

![Bản đồ độ sâu của một tách cà phê](man-hinh.jpg)

## Mở trên Windows

1. Lấy code về: `git pull` trong thư mục của repo `do-sau`. Nếu chưa có thư mục này:
   ```
   git clone https://github.com/minhquan-le-06/do-sau.git
   ```
2. Bấm đúp vào `do-sau\run.bat`. Trình duyệt sẽ tự mở app.

Máy cần Python 3.11 đến 3.14 bản 64-bit. Nếu chưa có, `run.bat` sẽ chỉ cách cài.
Lần đầu cần mạng để cài thư viện (khoảng 100 MB) và tải mô hình (99 MB). Từ lần sau app không cần mạng.
Mọi thứ nằm trong thư mục `do-sau`, nên muốn gỡ chỉ cần xóa thư mục đó. Đóng cửa sổ đen để tắt app.
App đang chạy mà bấm `run.bat` lần nữa thì trình duyệt mở lại app đó, không chạy thêm bản thứ hai.

App đọc được JPG, PNG, WebP, HEIC (ảnh iPhone), AVIF, TIFF, GIF và BMP. Bản trên Vercel chỉ đọc được những gì trình duyệt đọc được:
Chrome và Edge không mở HEIC và TIFF.

Trên macOS hoặc Linux, trong thư mục `do-sau` của repo:
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m do_sau
```

## Đưa lên Vercel

Bản trên Vercel là trang tĩnh: mô hình (27 MB) chạy bằng CPU ngay trong trình duyệt của người xem, nên gói miễn phí là đủ.
Ai có địa chỉ đều mở được trang, nhưng không ai thấy ảnh của người khác. Trang có yêu cầu máy tìm kiếm không đưa vào kết quả.

1. Mở [vercel.com/new](https://vercel.com/new) và đăng nhập bằng GitHub.
2. Bấm **Import** ở repo `do-sau`. Nếu không thấy repo, bấm liên kết chỉnh quyền GitHub ở đó và cho phép repo này.
3. Ở **Root Directory**, bấm **Edit** và chọn `do-sau`. Các mục khác để nguyên.
4. Bấm **Deploy**.

Nếu Vercel báo bị chặn vì tác giả của commit: gói miễn phí chỉ nhận commit do chính bạn tạo khi repo để riêng tư, còn commit mới nhất
có thể là của Claude. Hãy sửa một chữ trong tệp này ngay trên GitHub rồi bấm **Commit changes**, Vercel sẽ chạy lại với commit của bạn.

## Tốc độ

Thời gian mô hình chạy cho một ảnh, đo trên máy cloud 4 nhân (Xeon 2,1 GHz, không có GPU). Máy của bạn sẽ khác; app luôn hiện số đo thật.

| Độ chi tiết | Trên máy | Trong trình duyệt |
| --- | --- | --- |
| Nhanh | 0,15 giây | 0,4 giây |
| Vừa | 0,6 giây | 2,1 giây |
| Kỹ | 2,5 giây | 9,3 giây |

Khi bạn đổi lựa chọn, bản nhỏ của bản đồ và của ảnh xóa phông hiện trước, bản nét thay vào sau. Bản nào đã vẽ rồi thì hiện lại ngay.
Trên máy, app vẽ sẵn những gì các tab khác cần trong lúc bạn xem bản đồ. Máy vẽ chậm thì Ảnh 3D và Nghịch tự giảm nét lúc đang chuyển động
để nút vẫn ăn ngay, dừng lại một chút là nét đủ.

Xóa phông và Nghịch cần thêm một mạng nhỏ để tìm mép vật, khoảng 0,2 giây cho mỗi ảnh trên máy đó và chỉ chạy một lần.
Trên bản web, nếu mạng nhỏ này chưa tải được thì hai phần đó báo lỗi sau tối đa 20 giây, còn bản đồ vẫn dùng bình thường.

Trên máy, app giữ khoảng 1,4 GB RAM khi dùng Nhanh và Vừa, 2,6 GB khi dùng Kỹ (lúc cao nhất 3,2 GB).

Kỹ chạy mô hình hai lần: cỡ lớn để lấy nét mảnh như dây, cành cây; cỡ thường để giữ
đúng gần xa của cả cảnh. Muốn mép sắc hơn thì chọn Kỹ, còn về đúng sai thì Vừa đã bằng Kỹ.

## Độ chính xác

Đo bằng chính code của app, trên ảnh có sẵn đáp án:

| Bài đo | Nhanh | Vừa | Kỹ | Tác giả công bố |
| --- | --- | --- | --- | --- |
| DA-2K: chọn đúng điểm gần hơn trong 2 điểm (1.033 ảnh, 2.068 cặp) | 89,0% | 95,3% | 95,5% (*) | 95,3% |
| Ảnh có độ sâu đo bằng máy (300 ảnh trong nhà, ngoài trời, đường phố): sai số trung bình | 8,9% | 6,9% | 6,9% | |

- (*) Kỹ chậm nên mới đo 82 ảnh lấy ngẫu nhiên, 178 cặp. Trên đúng các ảnh đó Vừa được 96,6%, chênh 2 cặp, coi như ngang nhau.
- Sai nhiều hơn ở ảnh trong nhà, ngoài trời xa (93 đến 94%) và đồ trong suốt; ít sai nhất ở tranh vẽ và ảnh dưới nước (98 đến 99%).
- Sai số ở dòng hai là sau khi quy độ sâu tương đối của app ra mét bằng số đo thật.
- Chạy lại bài đo đầu: `python tests/score_da2k.py`, cách lấy ảnh ghi ở đầu tệp.

Mép vật, đo trên 125 ảnh chân dung có đường viền tách bằng tay, trong dải 10 pixel quanh viền (ảnh dài 960):

| Bài đo | Trước khi có mạng tìm mép | Bây giờ |
| --- | --- | --- |
| Nghịch: phần người bị nền lẫn vào hoặc bị mất | 5,8% | 5,1% |
| Xóa phông, lấy nét vào người: lệch so với ảnh ghép từ người và nền tách riêng (thang 0 đến 255) | 4,0 | 2,8 |
| Xóa phông, lấy nét vào nền sau lưng người: lệch như trên | 6,2 | 4,0 |

Chạy lại: `python tests/score_edges.py`.

Tách nền, trên cùng 125 ảnh chân dung, mở bằng chính trang của app. Phần chung là phần mà ảnh tách và đường viền tách tay cùng giữ, chia cho phần
mà ít nhất một bên giữ (100% là trùng khít):

| | Vừa mở tab, chưa bấm | Bấm một lần vào người |
| --- | --- | --- |
| Phần chung ở ảnh giữa | 98,0% | 98,1% |
| Số ảnh có phần chung trên 90% | 77% | 80% |
| Số ảnh cắt sai nhiều (phần chung dưới 70%) | 11% | 10% |

Các ảnh sai nhiều phần lớn là người tựa vào tường, ngồi trên bệ hay đứng sát lan can: ở chỗ chạm nhau, người và vật gần xa như nhau nên app không biết cắt ở đâu. Các ngưỡng của phần này
được chọn trên vài ảnh khác, không phải 125 ảnh này.

Sửa bằng cọ, trên 25 ảnh có phần chung dưới 90% sau khi bấm. Chưa có người thật quét thử: máy tự quét một nét qua giữa mảng sai lớn nhất, cọ to vừa lọt trong mảng đó.
Máy biết sẵn đường viền đúng, nên đây là mức mà cọ làm được, không phải mức mà ai cũng đạt:

| Số nét | 0 | 1 | 3 | 5 | 10 |
| --- | --- | --- | --- | --- | --- |
| Phần chung ở ảnh giữa | 70,8% | 76,3% | 88,2% | 89,2% | 93,0% |
| Số ảnh đạt trên 90% | 0 | 4 | 9 | 12 | 18 |
| Số ảnh còn dưới 70% | 12 | 11 | 3 | 1 | 1 |

Chạy lại: `python tests/score_cutout.py`.

## Giới hạn

- Độ sâu là tương đối trong từng ảnh (0 là xa nhất, 100 là gần nhất), không phải mét. Chỉ tab Phòng có mét.
- Tab Phòng chỉ thấy những gì ảnh thấy: sau lưng đồ vật là khoảng trống. Bản trên web chưa có tab này, vì mô hình và phần nắn hình chạy ngoài trình duyệt.
- Đo lên kính cửa sổ và gương dễ sai, vì mô hình thường nhìn xuyên qua. Hãy bấm vào khung thay vì vào mặt kính.
- Ảnh đã cắt bớt mà vẫn còn ghi ống kính thì app dùng nhầm ống kính, trừ khi tệp cũng ghi cỡ ảnh gốc.
- Ảnh lớn được thu về cạnh dài 3072 pixel trên máy, 2048 trong trình duyệt.
- Với cửa kính và gương, app thấy cảnh ở phía sau hoặc trong gương chứ không thấy mặt kính. Đây là kiểu sai nặng nhất trong bài đo.
- Bỏ sàn, mặt bàn có thể lấy luôn phần thấp của vật nằm sát mặt đó, như vành đĩa dưới tách cà phê. Bị vậy thì bỏ dấu ở ô này.
- Tách nền cắt theo gần xa, không nhận ra vật là gì: hai vật chạm nhau ở cùng khoảng cách sẽ dính vào nhau, và vật dựa sát tường thì khó cắt. Cọ sửa được những chỗ này, nhưng cọ không tự bám theo mép vật, và chỉ dùng được bằng chuột, bút hoặc ngón tay.
- Ảnh cho kính được dựng từ một ảnh duy nhất, phần nền lộ ra sau vật gần là app vẽ thêm. Mới kiểm bằng phép đo (chỗ càng gần thì hai mắt càng lệch), chưa xem qua kính thật.
- Ảnh 3D và Nghịch vẽ bằng WebGL 2, trình duyệt nào mới cũng có. Máy không có card đồ họa vẫn chạy nhưng giật, app tự giảm nét cho đỡ.
- Nước dâng từ mặt đất cần thấy nền đất, sàn hoặc mặt bàn. Ảnh chân dung hay cận cảnh không có nền thì chỉ dùng được kiểu ngập ống kính. Thỉnh thoảng app nhận nhầm nền phía sau là mặt đất.
- Tuyết đọng theo độ nghiêng mà mô hình đoán, nên đôi khi bám cả lên ngực áo trong ảnh chân dung.
- Mạng tìm mép học từ ảnh người và thú. Tóc và lông nay rõ hơn hẳn, nhưng sợi rất mảnh mà bản đồ độ sâu không thấy thì vẫn nhòe hoặc mất.
- Chỗ ba vật ở ba khoảng cách chạm nhau, trong tab Nghịch có thể còn vài đốm hoặc vệt mảnh.
- Chưa chạy trên máy Windows thật. `run.bat` mới chạy qua Wine, là phần mềm giả lập Windows, với numpy bản cũ hơn vì Wine thiếu một hàm.
- Chưa chạy trên Vercel thật. Trang mới được dựng bằng công cụ của Vercel và mở thử trong Chromium.

## Cho người sửa code

| Tệp | Việc |
| --- | --- |
| `do_sau/model.py` | tải và chạy mô hình, chạy mạng tìm mép |
| `do_sau/imaging.py` | đọc ảnh, vẽ bản đồ, xóa phông, tách nền |
| `do_sau/lens.py` | đọc tiêu cự ống kính từ thông tin trong tệp ảnh |
| `do_sau/graphs/` | sơ đồ của hai mô hình đo phòng có thêm lối bỏ phần khung trống, không chứa trọng số; `phong-3d/phong_3d/lean.py` (có từ PR 6) viết ra chúng |
| `do_sau/metric.py`, `room.py` | tab Phòng: mô hình cho ra mét; tìm tường, nắn góc vuông, tìm hướng lên trên |
| `do_sau/static/measure.js`, `room.js`, `space.js` | tab Phòng: thao tác; độ dài theo các số đã biết; dựng phòng 3D và tệp GLB |
| `do_sau/server.py` | máy chủ chỉ nghe trên máy này, giữ ảnh trong bộ nhớ |
| `do_sau/static/` | giao diện; `engine.js` và `imaging.js` thay cho Python khi chạy trên Vercel |
| `do_sau/static/mep.onnx` | mạng nhỏ tìm mép vật (1,2 MB); `tests/train_edges.py` là cách dạy ra nó |
| `do_sau/static/pick.js` | tab Tách nền: từ chỗ được bấm tìm ra vật và chỗ cắt phía sau |
| `do_sau/static/solid.js`, `behind.js` | ảnh 3D và phần nền vẽ thêm sau vật gần |
| `do_sau/static/toys.js`, `play.js` | tab Nghịch: `toys.js` lo thao tác, `play.js` vẽ |
| `do_sau/static/layers.js`, `places.js` | tab Nghịch: tách mép vật thành hai lớp; tìm mặt đất, khoảng cách và màu không khí |

Chạy test (lần đầu tải mô hình; phần so JavaScript với Python cần Node.js):
```
pip install -r requirements-dev.txt
python -m pytest -q
```
`tests/browser_check.cjs` và `tests/room_check.cjs` (tab Phòng) dùng app như người thật trong Chromium. Cách gọi ghi ở đầu tệp.
Sai số của tab Phòng được đo ở [`../phong-3d`](../phong-3d), qua chính máy chủ và mã của trang này.

## Nguồn

- Mô hình: [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small), Apache 2.0, bản ONNX của
  [onnx-community](https://huggingface.co/onnx-community/depth-anything-v2-small).
- Đo phòng: [Metric3D v2](https://github.com/YvanYin/Metric3D) (Hu và cộng sự, 2024), BSD 2-Clause, bản ONNX
  [Small](https://huggingface.co/onnx-community/metric3d-vit-small) và [Large](https://huggingface.co/onnx-community/metric3d-vit-large) của onnx-community.
  Sơ đồ trong `do_sau/graphs/` sửa từ hai bản đó.
- Mạng tìm mép do dự án này tự dạy, từ ảnh và đường viền tách tay của hai bộ phát hành theo giấy phép MIT:
  [P3M-10k](https://github.com/JizhiziLi/P3M) (Li, Ma, Zhang, Tao, "Privacy-Preserving Portrait Matting", ACM MM 2021) và
  [AM-2k](https://github.com/JizhiziLi/GFM) (Li, Zhang, Maybank, Tao, "Bridging Composite and Real", IJCV 2022). Bản quyền từng ảnh vẫn
  thuộc người chụp; repo này không chứa ảnh nào trong đó.
- Ảnh phòng ngủ ở mục Đo phòng do máy tính dựng, lấy từ [LayeredDepth-Syn](https://huggingface.co/datasets/princeton-vl/LayeredDepth-Syn) (Princeton Vision & Learning Lab), BSD 3-Clause.
- Ảnh mẫu: Rachel Michetti, CC0, lấy từ scikit-image. Phông chữ Barlow: SIL Open Font License.
