# ⚽ Hệ Trợ Giúp Quyết Định Tuyển Trạch Cầu Thủ Chuyển Nhượng

Bản demo ứng dụng **Hệ trợ giúp quyết định (DSS)** hỗ trợ Huấn luyện viên (HLV) lựa chọn cầu thủ trên thị trường chuyển nhượng, xây dựng bằng thuần Python (**Streamlit + Pandas + NumPy + Plotly**).

Hệ thống hiện thực hóa đầy đủ quy trình 4 bước từ báo cáo giữa kỳ học phần **Hệ trợ giúp quyết định (IT4341)** — kết hợp **Phương pháp Hội**, **Chuẩn hóa miền trị**, **AHP 2 cấp**, **SAW** và mở rộng đối chiếu với **TOPSIS**, **Phân tích Pareto**, **Phân tích độ nhạy** cùng công tắc bật/tắt nhóm **chỉ số trinh sát mô phỏng**.

---

## 1. Cấu trúc thư mục dự án

```text
HTGQD_demo/
├── app.py                                   # Giao diện Streamlit Dashboard (Sidebar + 6 Tab)
├── dss_engine.py                            # Lõi tính toán DSS (Lọc, Chuẩn hóa, AHP, SAW, TOPSIS, Độ nhạy)
├── test_dss_engine.py                       # Bộ kiểm thử tự động (unittest)
├── requirements.txt                         # Danh sách thư viện Python cần thiết
├── README.md                                # Tài liệu hướng dẫn dự án
├── player_features.csv                      # Dữ liệu đặc trưng đã tính sẵn C₁–C₈ & chỉ số mô phỏng (2.101 dòng)
├── player_extracted.csv                     # Dữ liệu hồ sơ & thống kê thô trích xuất (2.101 dòng)
├── Huongdandungdata.docx                    # Tài liệu hướng dẫn cấu trúc dữ liệu
└── 172906_HTGQD_Baocaogiuaky_Nhom13.docx    # Báo cáo giữa kỳ mô tả mô hình và ví dụ kiểm chứng
```

---

## 2. Dữ liệu sử dụng

Hệ thống hợp nhất 1-1 hai tệp dữ liệu theo khóa `(player_id, season)` gồm **2.101 cầu thủ** (mùa giải `2025`, phần lớn thuộc Top 5 giải VĐQG châu Âu: Premier League, La Liga, Serie A, Bundesliga, Ligue 1) thuộc 4 nhóm vị trí: `Attack` (592), `Midfield` (601), `Defender` (761), `Goalkeeper` (147).

### 8 tiêu chí chính (`C₁`–`C₈`) gom thành 4 nhóm kết quả (`KQ₁`–`KQ₄`)

| Nhóm | Tiêu chí | Ý nghĩa | Chiều tối ưu |
| :--- | :--- | :--- | :--- |
| **KQ₁ · Điểm chuyên môn** | `C₁` | Tiền đạo: Bàn/90' · Tiền vệ: Kiến tạo/90' · Hậu vệ & Thủ môn: Bàn thua đội/90' | Lợi ích (Riêng Hậu vệ & Thủ môn là **Chi phí**) |
| **KQ₁ · Điểm chuyên môn** | `C₂` | Tiền đạo: Kiến tạo/90' · Tiền vệ: Bàn/90' · Hậu vệ & Thủ môn: Tỷ lệ sạch lưới | Lợi ích |
| **KQ₂ · Thể lực & Ổn định** | `C₃` | Tổng số phút thi đấu trong mùa | Lợi ích |
| **KQ₂ · Thể lực & Ổn định** | `C₄` | Số phút trung bình mỗi lần ra sân | Lợi ích |
| **KQ₂ · Thể lực & Ổn định** | `C₅` | Số thẻ phạt / 90' (thẻ vàng + thẻ đỏ) | Chi phí |
| **KQ₃ · Tiềm năng** | `C₆` | Tuổi tại ngày tham chiếu (`2026-06-30`) | Chi phí |
| **KQ₄ · Tài chính & Hợp đồng** | `C₇` | Lương năm ước tính (triệu €/năm) | Chi phí |
| **KQ₄ · Tài chính & Hợp đồng** | `C₈` | Số tháng hợp đồng còn lại | **Lợi ích** hoặc **Chi phí** (tùy HLV chọn) |

### Nhóm tiêu chí trinh sát nội bộ mô phỏng (`KQ₅` — có thể Bật/Tắt)

Khi bật công tắc ở thanh điều khiển, HLV có thể chọn đưa thêm từng tiêu chí hoặc cả 4 tiêu chí mô phỏng vào mô hình:
- `speed` (`S₁`): Tốc độ (thang 1–100) — **Lợi ích**
- `stamina` (`S₂`): Thể lực (thang 1–100) — **Lợi ích**
- `heading` (`S₃`): Đánh đầu (thang 1–100) — **Lợi ích**
- `injury_days` (`S₄`): Số ngày chấn thương mùa trước — **Chi phí**

---

## 3. Quy trình & Mô hình ra quyết định

1. **Bước 1 — Sàng lọc ràng buộc (Phương pháp Hội)**:
   - Bắt buộc lọc theo vị trí (`position`) trước vì ý nghĩa và chiều của `C₁`, `C₂` khác nhau giữa các tuyến.
   - Lọc đồng thời theo vị trí chi tiết (`sub_position`), giải đấu, khoảng giá trị thị trường `[Bmin, Bmax]`, khoảng lương `[Lmin, Lmax]`, độ tuổi `[Tmin, Tmax]`, số phút tối thiểu `Pmin`, chiều cao tối thiểu, chân thuận, và cách xử lý 199 cầu thủ bị thiếu hạn hợp đồng (`contract_missing = True`: loại bỏ, điền `0`, hoặc điền trung vị).
2. **Bước 2 — Chuẩn hóa miền trị**:
   - Tiêu chí lợi ích: $r_{ij} = \frac{x_{ij}}{\max_k x_{kj}}$
   - Tiêu chí chi phí (đảo chiều bằng hiệu): $x'_{ij} = \max_k x_{kj} - x_{ij}, \quad r_{ij} = \frac{x'_{ij}}{\max_k x'_{kj}}$
3. **Bước 3 — Xác định trọng số**:
   - **AHP 2 cấp**: So sánh cặp theo thang Saaty (`1/9` đến `9`) ở Cấp 1 giữa các nhóm `KQ` để lấy $W_k$, và Cấp 2 trong từng nhóm để lấy $v_j$, suy ra $w_j = W_k \cdot v_j$. Tính tỷ số nhất quán $CR$ (cảnh báo khi $CR > 0.10$).
   - **Bộ trọng số gợi ý & Thanh trượt**: Tích hợp sẵn 4 bộ trọng số chiến lược (`Cân bằng`, `Tấn công`, `Trẻ, tiết kiệm`, `Sẵn sàng đá ngay`), bộ `Mẫu AHP Báo cáo (Bảng B.5)` và thanh trượt tự động chuẩn hóa $\sum w_j = 1$.
4. **Bước 4 — Tính điểm & Xếp hạng**:
   - **SAW**: $KQ_k(i) = \sum_{j \in k} v_j r_{ij}$ và $S_{\text{SAW}}(i) = \sum_k W_k \cdot KQ_k(i) = \sum_j w_j r_{ij}$.
   - **TOPSIS**: Hỗ trợ chuẩn hóa **Vector Euclid** (chuẩn TOPSIS) hoặc trên miền $r_{ij}$, tính khoảng cách tới phương án lý tưởng tốt $D_i^+$ và xấu $D_i^-$, suy ra $C^*(i) = \frac{D_i^-}{D_i^+ + D_i^-}$.
   - Tính hệ số tương quan thứ hạng **Spearman ($\rho$)** giữa SAW và TOPSIS.

---

## 4. Các chức năng trên giao diện Dashboard

- **Thanh điều khiển bên trái (Sidebar)**: Chọn vị trí, chiến lược CLB (`S1`–`S4`), sơ đồ chiến thuật tham khảo (`L1`–`L4`), bộ lọc ràng buộc cứng, bật/tắt nhóm tiêu chí mô phỏng `KQ₅`, chọn phương pháp trọng số và chế độ xếp hạng.
- **Tab 1 · Xếp hạng & Điểm thành phần**: Thẻ KPI tổng quan, bảng xếp hạng SAW/TOPSIS, biểu đồ cột chồng phân rã đóng góp $W_k \cdot KQ_k$ cho Top 10, và nút xuất danh sách rút gọn ra file CSV.
- **Tab 2 · Trọng số (AHP / Sliders)**: Nhập so sánh cặp Saaty 2 cấp, nút **Nạp mẫu Báo cáo (Bảng B.4)**, bảng kiểm tra $CR$, hoặc chỉnh thanh trượt trực tiếp.
- **Tab 3 · So sánh Đối đầu (Radar)**: Chọn 2–4 ứng viên để xem thẻ hồ sơ thi đấu chi tiết và 2 biểu đồ Radar (theo nhóm `KQ` và theo từng tiêu chí $r_{ij}$).
- **Tab 4 · SAW vs TOPSIS & Pareto**: Biểu đồ phân tán *Giá trị thị trường vs Điểm phù hợp* kèm đường biên hiệu quả **Pareto** (tìm món hời chuyển nhượng) và bảng đối chiếu $D^+, D^-, C^*, S(i), \Delta\text{Hạng}$.
- **Tab 5 · Phân tích Độ nhạy (What-If)**: Quét trọng số một nhóm `KQ` từ `5%` đến `95%` để quan sát sự thay đổi điểm số và điểm đảo ngôi Top 1 trên cả SAW lẫn TOPSIS.
- **Tab 6 · Ma trận & Kiểm chứng Báo cáo**: Xem trực tiếp ma trận gốc $X$, chuẩn hóa $R$, ma trận có trọng số TOPSIS $U$ ($A^+, A^-$) và bảng đối chiếu tự động ví dụ 5 ứng viên giả định `A₁..A₅` (Bảng B.3–B.6 trong báo cáo giữa kỳ).

---

## 5. Hướng dẫn cài đặt & chạy ứng dụng

### Yêu cầu môi trường
- Python `>= 3.10` (đã kiểm thử trên Python `3.14`).

### Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### Khởi chạy bản Demo
```powershell
streamlit run app.py
```
Sau khi chạy lệnh trên, trình duyệt sẽ tự mở giao diện ứng dụng tại địa chỉ `http://localhost:8501`.

---

## 6. Chạy kiểm thử tự động

Để kiểm tra tính chính xác của toàn bộ công thức AHP, chuẩn hóa miền trị, SAW, TOPSIS, ví dụ Bảng B.3–B.6 trong báo cáo và công tắc bật/tắt tiêu chí mô phỏng:

```powershell
python -m unittest test_dss_engine.py -v
```
