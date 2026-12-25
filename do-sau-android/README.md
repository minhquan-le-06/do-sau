# Độ Sâu cho Android

App [Độ Sâu](../do-sau/README.md) trên điện thoại: bản đồ độ sâu, xóa phông, ảnh 3D và đồ chơi trong ảnh.
Mô hình nằm sẵn trong app và chạy trên CPU của máy. App **không xin quyền nào, kể cả quyền mạng**, nên ảnh không thể rời khỏi điện thoại.

Cần Android 10 trở lên, máy 64-bit, và Android System WebView bản còn mới (CH Play tự cập nhật).

## Cài

1. Chép tệp `do-sau-1.0.apk` vào điện thoại rồi bấm vào nó.
2. Android hỏi có cho phép cài app từ nguồn này không: chọn cho phép, rồi **Cài đặt**.
3. Nếu Play Protect cảnh báo app lạ: chọn cài tiếp. App không có trên CH Play nên Google không biết nó.

Bản sau cài đè lên bản trước được, miễn là ký cùng một khóa (xem dưới).

## Khác gì bản trên máy tính

- Mở ảnh từ thư viện, chụp ngay, hoặc ở app khác bấm **Chia sẻ** rồi chọn Độ Sâu. Đọc được cả HEIC.
- Ảnh và video lưu vào album **Độ Sâu** trong thư viện ảnh, có nút **Xem** và **Chia sẻ** ngay sau khi lưu.
- Ngón tay thay cho chuột: kéo để rọi đèn, chạm để treo đèn, chụm hoặc xòe hai ngón để đẩy đèn và chữ ra sau hay lên trước.
- Ảnh 3D nghiêng theo điện thoại nếu bật **Nghiêng theo điện thoại**.
- Dùng mô hình 27 MB như bản web, thay cho bản 99 MB trên máy tính. Ảnh lớn được thu về cạnh dài 2048 pixel.
- Chưa có tab **Phòng**: nó cần mô hình lớn của bản máy tính.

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
| `app/src/main/page/networks.js` | thay cho tệp cùng tên của bản web: nhờ app chạy mạng thay vì chạy trong trình duyệt |
| `app/src/main/page/android.js`, `android.css` | phần thêm vào trang: nút chụp ảnh, lưu, nghiêng, bố cục cho màn hình nhỏ |

Thử:
- `./gradlew testDebugUnitTest`: phần Kotlin không cần điện thoại. Khi dựng, Gradle cũng báo lỗi nếu có thư viện nào mang theo quyền mạng.
  ONNX Runtime có mang theo, cùng phần báo cáo cách dùng về Microsoft; cả hai đã bị bỏ.
- `python -m pytest tests`: trang của `do-sau` còn khớp với phần Android không.
- `node tests/phone_check.cjs <thư mục>`: dùng app bằng cảm ứng trong Chromium; thêm `--phone` để chạy trên điện thoại hoặc máy giả lập thật.
