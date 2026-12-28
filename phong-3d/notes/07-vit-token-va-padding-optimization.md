# 07. Tối Ưu ViT Không Cần Train Lại: Masked-Padding Token Drop & Token Merging (ToMe)

> Giải phẫu toán học và kết quả đo thực nghiệm 2 kỹ thuật giảm token cho Vision Transformer trên CPU không cần huấn luyện lại trong [`phong-3d/phong_3d/vit_opt.py`](../phong_3d/vit_opt.py) (số liệu thật lưu tại [`results-vit-opt.json`](../results-vit-opt.json)).

---

## 1. Gốc Rễ Chi Phí Của ViT Trên Phần Cứng Thấp

Với một khối ViT-Small (`D = 384`, `H = 6`, `MLP = 4D`, `L = 12` tầng), số phép toán dấu phẩy động (FLOPs) cho $N$ tokens là:
$$\text{FLOPs}_{\text{block}}(N) = 2\Big(12 N D^2 + 2 N^2 D\Big)$$
Khi $N$ lớn (ví dụ khung chuẩn `616 × 1064` của Metric3D v2 có $N = 44 \times 76 = 3344$ patch tokens):
- Thành phần tuyến tính $12 N D^2$ tăng tuyến tính theo $N$.
- Thành phần Self-Attention $2 N^2 D$ tăng **bình phương** theo $N$, đồng thời ma trận attention `H × N × N` chiếm $6 \times 3344^2 \times 4\text{ bytes} \approx \mathbf{268\text{ MB}}$ cho mỗi tầng — vượt xa L3 Cache của CPU và gây nghẽn băng thông bộ nhớ cực nặng!

---

## 2. Kỹ Thuật 1: Bài Toán 56% Padding Waste Trên Ảnh Dọc `3:4` Của Metric3D v2

### 2.1. Đo thật trên ONNX Runtime: Full Frame (`616×1064`) vs Snug Frame (`616×462`)
Do `metric3d-v2-small-674a6650.onnx` hỗ trợ chiều `(height, width)` động, ta chạy đo trực tiếp trên 3 ảnh dọc `3:4` (`phong_3x4`, `coffee_3x4`, `stereo_3x4`) giữa khung chuẩn đệm viền (`Full`) và khung cắt sát không viền (`Snug`):

| Chế độ (Metric3D v2 Small ONNX) | Tensor `(H×W)` | Số tokens ($N$) | ViT 12-tầng (GFLOPs) | `p50` (ms) | Speedup | Peak RSS (MB) | Raw AbsRel vs Full | Scale-Aligned AbsRel | Spearman $\rho$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Canonical Frame** | `616 × 1064` | 3,344 | 348.12 | 3097.5 | 1.00× | 933.9 | 0.00% | 0.00% | 1.0000 |
| **Snug Frame (cắt viền)** | `616 × 462` | **1,452** | **100.52** | **934.3** | **3.32×** | **674.0 (-260 MB)** | **27.78%** | **7.58%** | **0.8997** |

**Phát hiện then chốt**:
- Cắt bỏ phần đệm (`Snug`) tăng tốc **3.32×** (`3.10 s → 0.93 s`) và tiết kiệm **260 MB Peak RSS** trên chính file ONNX hiện có!
- **Nhưng tại sao `Snug` làm lệch độ sâu thô tới `27.78%` (và vẫn lệch `7.58%` sau khi căn tỉ lệ)?**
  - Vì khi đưa thẳng ảnh `616×462` vào ONNX, tầng nội suy `positional_embedding` tự co giãn lưới tọa độ `44×76` thành `44×33`, làm biến dạng trường nhìn chuẩn hóa (*Canonical Camera Space*) mà Metric3D được huấn luyện! Đây cũng chính là lý do README của `phong-3d` từng ghi nhận "khung vừa khít ảnh (`snug`) kém hơn với bản Large".

### 2.2. Giải pháp đúng bản chất: Masked-Padding Token Drop
Thay vì bóp `positional_embedding` như `Snug`, **Masked-Padding Token Drop** thực hiện 4 bước:
1. Nhúng ảnh dọc vào đúng lưới chuẩn `44 × 76` và cộng **đúng `positional_embedding` của khung `616 × 1064`** (mọi patch thật giữ nguyên tọa độ hình học chuẩn!).
2. Dùng mặt nạ `active_mask` **loại bỏ 1,848 padding tokens** (`55.26%` lưới), chỉ giữ `1,496` active tokens đi vào các khối Attention + MLP.
3. Sau tầng Encoder cuối, khôi phục (scatter) `1,496` tokens về đúng vị trí cũ trên lưới `(44, 76, D)` trước khi đưa vào decoder DPT/ConvGRU.

Kết quả đo thực tế trên `ViTSmallEncoder` ([`results-vit-opt.json`](../results-vit-opt.json)):

| Phương pháp (lưới `44×76`) | Tokens đầu vào | Tokens tính Attention | ViT 12-tầng (GFLOPs) | Giảm FLOPs | Latency CPU (ms) | Tăng tốc CPU | Active Cosine Sim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Attention** | 3,344 | 3,344 | 348.12 | 1.00× | 6985.3 | 1.00× | 1.0000 |
| **Masked-Padding Token Drop** | 3,344 | **1,496 (-55.3%)** | **104.78** | **3.32×** | **1060.4** | **6.59×** | 0.8846 |

- **Tại sao CPU tăng tốc tới `6.59×` (vượt cả mức giảm FLOPs `3.32×`)?** Vì ma trận Attention giảm từ `3344²` xuống `1496²` (**nhỏ hơn 5.0×**), tránh tràn L3 Cache!
- **Lưu ý độ tương đồng `0.8846`**: các padding token trong mô hình gốc vẫn đóng vai trò như "attention sink" nhỏ trong phép `softmax`; muốn đạt độ khớp $> 0.99$ khi triển khai thực tế vào Metric3D ONNX, chỉ cần export lại đồ thị ONNX có bước `Gather` (lọc active tokens sau `pos_embed`) + `ScatterND` trước decoder (có thể kèm 1 epoch fine-tune nhẹ trên ảnh dọc).

---

## 3. Kỹ Thuật 2: Token Merging (ToMe — Bolya et al., ICLR 2023) Cho Ảnh Phòng Trong Nhà

### 3.1. Cơ chế Bipartite Soft Matching + Proportional Attention + Unmerging
Khác với ảnh tự nhiên giàu chi tiết, ảnh chụp **phòng trong nhà** có 50–70% diện tích là **tường phẳng, trần nhà, sàn nhà** — hàng trăm patch liền kề có đặc trưng gần như trùng hệt nhau!

ToMe khai thác tính dư thừa này qua 4 bước (cài đặt đầy đủ trong `tome_bipartite_merge` & `tome_unmerge` của [`vit_opt.py`](../phong_3d/vit_opt.py)):
1. **Phân đôi xen kẽ**: tách tập token hiện tại thành $A$ (chỉ số chẵn) và $B$ (chỉ số lẻ).
2. **So khớp mềm (Bipartite Soft Matching)**: tính cosine similarity giữa $A$ và $B$ bằng trung bình khóa chú ý (`mean attention key` $K$), chọn $r$ cặp $(a, b)$ giống nhau nhất.
3. **Gộp có trọng số + Proportional Attention**:
   $$x_{\text{new}} = \frac{s_a x_a + s_b x_b}{s_a + s_b}, \quad s_{\text{new}} = s_a + s_b, \quad \text{Attn} = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}} + \log s\right)$$
   Thành phần $\log s$ bảo đảm một token đại diện cho $s$ patch gốc vẫn giữ đúng trọng số biểu quyết trong `softmax`!
4. **Hoàn tác không gian (`tome_unmerge`)**: lưu lại bảng ánh xạ `in_to_out` ở mỗi tầng; trước khi vào decoder mật độ dày (DPT), chiếu ngược lại toàn bộ lưới `(H_p, W_p)` với chi phí $O(N)$ gần như bằng 0.

### 3.2. Kết quả Quét Tỉ Lệ Gộp `r` Trên 3 Loại Cảnh (`28×37 = 1,036` tokens)

| `r` / tầng | Tokens còn lại | Giảm tokens | GFLOPs (12T) | **Phòng tường phẳng** (`rel_L2` / Speedup) | **Ảnh phòng thật `phong.jpg`** (`rel_L2` / Speedup) | **Ảnh nhiều chi tiết `astronaut`** (`rel_L2` / Speedup) |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| `0` | 1,036 | 0.0% | 63.78 | `0.0000` (1.00×) | `0.0000` (1.00×) | `0.0000` (1.00×) |
| `32` | 908 | -12.4% | 59.97 | `0.0007` (1.00×) | `0.0002` (0.98×) | `0.0077` (1.06×) |
| `64` | 780 | -24.7% | 56.30 | `0.0010` (1.19×) | `0.0007` (1.12×) | `0.0207` (1.13×) |
| **`96`** | **652** | **-37.1%** | **52.76** | **`0.0014` (1.32×)** | **`0.0028` (1.23×)** | `0.0489` (1.28×) |
| **`128`** | **524** | **-49.4%** | **49.35** | **`0.0021` (1.47×)** | **`0.0132` (1.30×)** | **`0.0902` (1.42×)** |

### Kết luận thực nghiệm cực kỳ sắc nét:
- Khi cắt **một nửa số token (`-49.4%`, `r=128`)**, tốc độ CPU tăng **1.30–1.47×**:
  - Trên **phòng tường phẳng**, sai số đặc trưng sau unmerge chỉ **0.21%** (`cosine_sim = 1.00000`) — gần như không mất mát gì!
  - Trên **ảnh phòng thật `phong.jpg`**, ở `r=96` (`-37.1%` tokens) sai số chỉ **0.28%** (`cosine_sim = 1.00000`), và ở `r=128` (`-49.4%` tokens) chỉ **1.32%** (`cosine_sim = 0.99992`)!
  - Trong khi đó, trên ảnh giàu họa tiết (`astronaut`), cùng mức `r=128` gây sai số **9.02%** — **lớn hơn 44×** so với phòng tường phẳng và **6.8×** so với ảnh phòng thật `phong.jpg`!
- **Khuyến nghị thiết kế**: với ứng dụng đo phòng trong nhà (`do-sau` tab Phòng / `phong-3d`), kết hợp **Masked-Padding Token Drop** (cho ảnh dọc `3:4`) + **ToMe mức nhẹ (`r = 64–96`)** trên các tầng giữa của ViT là hướng tối ưu không cần huấn luyện lại cực kỳ tiềm năng cho CPU-only.
