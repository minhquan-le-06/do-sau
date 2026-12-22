# Độ Sâu

App xem chiều sâu của một bức ảnh bằng Depth Anything V2, chạy hoàn toàn trên CPU. Thả ảnh vào, bạn có:

- **Bản đồ**: tô màu theo độ gần xa, có đường đồng mức như hải đồ. Rê chuột để đọc số.
- **Xóa phông**: bấm vào chỗ muốn rõ nét, phần còn lại mờ dần như chụp bằng ống kính khẩu lớn.
- **Ảnh 3D**: nghiêng bức ảnh để thấy vật gần và vật xa tách ra.

Cả ba đều lưu được thành tệp. Ảnh không rời khỏi máy bạn.

![Bản đồ độ sâu của một tách cà phê](man-hinh.jpg)

## Mở trên Windows

1. Lấy code về: `git pull` trong thư mục `night-shift`. Nếu chưa có thư mục này:
   ```
   git clone https://github.com/minhquan-le-06/night-shift.git
   ```
2. Bấm đúp vào `projects\do-sau\run.bat`. Trình duyệt sẽ tự mở app.

Máy cần Python 3.11 đến 3.14 bản 64-bit. Nếu chưa có, `run.bat` sẽ chỉ cách cài.
Lần đầu cần mạng để cài thư viện (khoảng 100 MB) và tải mô hình (99 MB). Từ lần sau app không cần mạng.
Mọi thứ nằm trong thư mục `do-sau`, nên muốn gỡ chỉ cần xóa thư mục đó. Đóng cửa sổ đen để tắt app.

Trên macOS hoặc Linux, trong thư mục `projects/do-sau`:
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m do_sau
```

## Đưa lên Vercel

Bản trên Vercel là trang tĩnh: mô hình (27 MB) chạy bằng CPU ngay trong trình duyệt của người xem, nên gói miễn phí là đủ.
Ai có địa chỉ đều mở được trang, nhưng không ai thấy ảnh của người khác. Trang có yêu cầu máy tìm kiếm không đưa vào kết quả.

1. Mở [vercel.com/new](https://vercel.com/new) và đăng nhập bằng GitHub.
2. Bấm **Import** ở repo `night-shift`. Nếu không thấy repo, bấm liên kết chỉnh quyền GitHub ở đó và cho phép repo này.
3. Ở **Root Directory**, bấm **Edit** và chọn `projects/do-sau`. Các mục khác để nguyên.
4. Bấm **Deploy**.

Nếu Vercel báo bị chặn vì tác giả của commit: gói miễn phí chỉ nhận commit do chính bạn tạo khi repo để riêng tư, còn commit mới nhất
có thể là của Claude. Hãy sửa một chữ trong tệp này ngay trên GitHub rồi bấm **Commit changes**, Vercel sẽ chạy lại với commit của bạn.

## Tốc độ

Thời gian mô hình chạy cho một ảnh, đo trên máy cloud 4 nhân (Xeon 2,1 GHz, không có GPU). Máy của bạn sẽ khác; app luôn hiện số đo thật.

| Độ chi tiết | Trên máy | Trong trình duyệt |
| --- | --- | --- |
| Nhanh | 0,15 giây | 0,7 giây |
| Vừa | 0,7 giây | 2,8 giây |
| Kỹ | 2,5 giây | 9 đến 12 giây |

Mức Kỹ trên máy cần khoảng 2 GB RAM trống.

## Giới hạn

- Độ sâu là tương đối trong từng ảnh (0 là xa nhất, 100 là gần nhất), không phải mét.
- Ảnh lớn được thu về cạnh dài 3072 pixel trên máy, 2048 trong trình duyệt.
- Chưa đọc được ảnh HEIC của iPhone.
- Chưa chạy trên máy Windows thật. `run.bat` mới chạy qua Wine, là phần mềm giả lập Windows, với numpy bản cũ hơn vì Wine thiếu một hàm.
- Chưa chạy trên Vercel thật. Trang mới được dựng bằng công cụ của Vercel và mở thử trong Chromium.

## Cho người sửa code

| Tệp | Việc |
| --- | --- |
| `do_sau/model.py` | tải và chạy mô hình |
| `do_sau/imaging.py` | đọc ảnh, vẽ bản đồ, xóa phông |
| `do_sau/server.py` | máy chủ chỉ nghe trên máy này, giữ ảnh trong bộ nhớ |
| `do_sau/static/` | giao diện; `engine.js` và `imaging.js` thay cho Python khi chạy trên Vercel |

Chạy test (lần đầu tải mô hình; phần so JavaScript với Python cần Node.js):
```
pip install -r requirements-dev.txt
python -m pytest -q
```
`tests/browser_check.cjs` dùng app như người thật trong Chromium. Cách gọi ghi ở đầu tệp.

## Nguồn

- Mô hình: [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small), Apache 2.0, bản ONNX của
  [onnx-community](https://huggingface.co/onnx-community/depth-anything-v2-small).
- Ảnh mẫu: Rachel Michetti, CC0, lấy từ scikit-image. Phông chữ Barlow: SIL Open Font License.
