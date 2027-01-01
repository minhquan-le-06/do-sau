# Độ Sâu cho Android

App [Độ Sâu](../do-sau/README.md) trên điện thoại: bản đồ độ sâu, xóa phông, tách nền, ảnh 3D và đồ chơi trong ảnh.
Mô hình nằm sẵn trong app và chạy trên CPU của máy. App **không xin quyền nào, kể cả quyền mạng**, nên ảnh không thể rời khỏi điện thoại.

Cần Android 10 trở lên, máy 64-bit, và Android System WebView bản còn mới (CH Play tự cập nhật).

## Cài

1. Chép tệp `do-sau-1.2.apk` vào điện thoại rồi bấm vào nó.
2. Android hỏi có cho phép cài app từ nguồn này không: chọn cho phép, rồi **Cài đặt**.
3. Nếu Play Protect cảnh báo app lạ: chọn cài tiếp. App không có trên CH Play nên Google không biết nó.

Bản sau cài đè lên bản trước được, miễn là ký cùng một khóa (xem dưới).

## Khác gì bản trên máy tính

- Mở ảnh từ thư viện, chụp ngay, hoặc ở app khác bấm **Chia sẻ**, **Mở bằng** hay **Chỉnh sửa bằng** rồi chọn Độ Sâu. Ảnh gốc giữ nguyên. Đọc được cả HEIC.
- Giữ biểu tượng app rồi chọn **Chụp ảnh** hoặc **Chọn ảnh** để vào thẳng việc đó (sau lần mở app đầu tiên).
- Ảnh và video lưu vào album **Độ Sâu** trong thư viện ảnh, có nút **Xem** và **Chia sẻ** ngay sau khi lưu.
- Ngón tay thay cho chuột: kéo để rọi đèn, chạm để treo đèn, chụm hoặc xòe hai ngón để đẩy đèn và chữ ra sau hay lên trước.
- Ảnh 3D nghiêng theo điện thoại nếu bật **Nghiêng theo điện thoại**, và làm được **hình nền 3D** (xem dưới).
- Dùng mô hình 27 MB như bản web, thay cho bản 99 MB trên máy tính. Ảnh lớn được thu về cạnh dài 2048 pixel.
- Chưa có tab **Phòng**: nó cần mô hình lớn của bản máy tính.

## Hình nền 3D

Trong tab **Ảnh 3D**, chỉnh **Độ nổi** rồi bấm **Đặt làm hình nền 3D**. Android mở màn hình xem trước của chính nó, có nút để đặt cho
màn hình chính hoặc cả màn hình khóa. Nghiêng điện thoại thì vật gần và vật xa tách ra.

- Ảnh phủ kín màn hình nên hai bên của ảnh ngang bị cắt. Ảnh dọc hợp nhất.
- Muốn đổi ảnh thì bấm lại nút đó với ảnh khác. Hình nền cũ giữ nguyên cho tới khi bạn đồng ý trong màn hình xem trước.
  Vì vậy danh sách hình nền động của máy có ba mục Độ Sâu: luôn còn một mục trống cho ảnh mới.
- Cần cảm biến xoay (con quay hồi chuyển). Máy không có thì app báo ngay.
- Hình nền chỉ vẽ lại khi đang nhìn thấy nó và máy đang xoay. Bật **Tiết kiệm pin** thì nó đứng yên. Chưa đo tốn bao nhiêu pin.
- Gỡ app thì hình nền cũng mất.

## Đã đo gì, và chưa thử gì

**Chưa chạy trên điện thoại thật.** App mới được thử từng phần: phần Android trên máy Android 15 giả lập, phần trang trong Chromium trên máy tính.
Trang chưa mở được trong WebView của máy giả lập: WebView tự dừng khi máy không có tăng tốc ảo hóa, kể cả trong app xem HTML có sẵn của Android.

Vì vậy chưa ai thấy những việc này chạy, nên thử trước khi dùng thật:
- app mở lên, mở một ảnh, xoay ngang, chuyển sang app khác rồi quay lại;
- chụp ảnh, nhận ảnh qua nút Chia sẻ và gửi ảnh đi;
- giữ biểu tượng app để chọn lối tắt (mỗi lối tắt thì đã thử riêng, xem dưới);
- bấm nút **Đặt làm hình nền 3D** trong app (màn hình xem trước của Android thì đã thử riêng, xem dưới);
- tốc độ, bộ nhớ, độ nóng và pin.

Trên máy Android 15 giả lập (`connectedDebugAndroidTest`, và xoay cảm biến bằng lệnh của máy giả lập):

| Việc | Kết quả |
| --- | --- |
| Đọc HEIC; ảnh 25 megapixel chụp dọc bị lưu nằm ngang | đọc được; ảnh đứng lại đúng chiều và thu nhỏ vừa phải |
| App khác đưa ảnh sang bằng **Mở bằng** và **Chỉnh sửa bằng** | app nhận đúng từng byte của ảnh |
| Lối tắt **Chụp ảnh** và **Chọn ảnh**, lúc app chưa mở và đang mở | máy ảnh và thư viện mở ra; trang đang mở không bị đóng |
| Lưu ảnh và video | nằm trong album **Độ Sâu** |
| Mô hình độ sâu, so với bản Python ở cùng cỡ | tương quan 0,994 |
| Hình nền, so với tab Ảnh 3D | lệch trung bình 1,4 trên 255; hai góc nhìn khác nhau thì lệch 13 |
| Màn hình xem trước của Android hiện ảnh 3D; bấm **Set wallpaper** rồi chọn màn hình chính | hình nền cũ giữ nguyên cho tới lúc chọn, rồi mới đổi |
| Hệ thống đổi màu trong lúc app đang mở, như khi đổi hình nền | app không tự mở lại |
| Xoay máy sang hai bên rồi để yên | ảnh nghiêng theo mỗi bên, sau 30 giây tự về giữa |
| Xoay máy khi đang bật Tiết kiệm pin, rồi sau khi tắt | hình nền đứng yên, rồi nghiêng theo. Chưa thử bật đúng lúc nó đang nghiêng |

Trên máy tính (Intel Xeon 2,3 GHz, 4 nhân, Linux):

| Việc | Kết quả |
| --- | --- |
| Tệp cài | 49 MB, chỉ cho máy arm64, trong đó mô hình 27 MB |
| Dùng bằng cảm ứng trong Chromium, cỡ điện thoại và máy tính bảng, phần Kotlin được đóng thế | năm tab, sáu trò, tách nền, kính, lưu ảnh và video, gửi hình nền đều chạy |
| Cả app và bản Python nhận cùng một tệp ảnh, thang 0 đến 1 | lệch trung bình 0,004 đến 0,006; riêng một ảnh ở mức Nhanh lệch 0,012, vì trình duyệt thu nhỏ ảnh hơi khác Python |
| Mô hình chạy một ảnh vuông | 0,3 đến 0,5 giây ở Nhanh, 1,2 đến 1,6 giây ở Vừa |
| Bộ nhớ cao nhất khi chạy mô hình | khoảng 0,4 GB ở Vừa, 0,9 GB ở Kỹ |

## Dựng từ mã nguồn

Cần JDK 17 trở lên và Android SDK (cài Android Studio là có cả hai). Lần đầu tự tải mô hình.
```
gradlew.bat assembleRelease        (Windows)
./gradlew assembleRelease          (macOS, Linux)
```
Tệp cài nằm ở `app/build/outputs/apk/release/`. Trang giao diện được lấy từ `../do-sau/do_sau/static` lúc dựng,
nên sửa giao diện ở đó rồi dựng lại là Android có theo.

Khóa ký không nằm trong git. Đặt `DO_SAU_KEYSTORE` (đường dẫn tệp khóa) và `DO_SAU_KEYSTORE_PASSWORD` để ký bằng khóa thật; không đặt thì app được ký
bằng khóa thử của máy đang dựng. Android không cho cài đè app ký bằng khóa khác: phải gỡ bản cũ trước.

| Tệp | Việc |
| --- | --- |
| `app/src/main/kotlin/app/dosau/MainActivity.kt` | mở trang, chuyển ảnh qua lại với app khác |
| `.../Networks.kt` | chạy hai mạng bằng ONNX Runtime |
| `.../Photos.kt`, `Gallery.kt` | nhận ảnh vào, lưu ảnh ra |
| `.../Wire.kt` | dạng dữ liệu trang và app gửi cho nhau |
| `.../Wallpaper.kt`, `Relief.kt`, `Lean.kt` | hình nền 3D: lúc nào vẽ, vẽ gì, nghiêng bao nhiêu. Hai chương trình đồ họa lấy thẳng từ `solid.js` lúc dựng |
| `app/src/main/page/networks.js` | thay cho tệp cùng tên của bản web: nhờ app chạy mạng thay vì chạy trong trình duyệt |
| `app/src/main/page/android.js`, `android.css` | phần thêm vào trang: nút chụp ảnh, lưu, nghiêng, bố cục cho màn hình nhỏ |

Thử:
- `./gradlew testDebugUnitTest`: phần Kotlin không cần điện thoại. Khi dựng, Gradle cũng báo lỗi nếu có thư viện nào mang theo quyền mạng.
  ONNX Runtime có mang theo, cùng phần báo cáo cách dùng về Microsoft; cả hai đã bị bỏ.
- `python -m pytest tests`: trang của `do-sau` còn khớp với phần Android không.
- `./gradlew connectedDebugAndroidTest`: trên điện thoại hoặc máy giả lập thật. HEIC, ảnh xoay, thư viện, hai mạng, và hình nền có giống tab Ảnh 3D không.
  Sửa `solid.js` hay `behind.js` thì chạy `phone_check.cjs` rồi `node tests/wall_samples.cjs <thư mục>` để làm lại mẫu so.
- `node tests/phone_check.cjs <thư mục>`: dùng app bằng cảm ứng trong Chromium; thêm `--phone` để chạy trên điện thoại hoặc máy giả lập thật.
