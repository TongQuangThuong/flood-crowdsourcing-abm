# Thử nghiệm điều phối trước Pha 4

Ở seed 42 sau khi sửa, TH2 giảm **22.914 người-phút nguy hiểm (3,90%)** và có ít hơn **40 người còn nguy hiểm lúc 20h** so với TH1. Cả hai trường hợp đều cải thiện so với bản cũ. Mức giảm tương đối của TH2 so với TH1 trước sửa là 5,46%.

## Kết quả trên cùng kịch bản

Lũ tháng 10/2025 tại Huế, 05h–20h, `oct2025_s42_offp00_base`. Giữ nguyên 1.000 hộ, 3.656 người, 40 đội chính thức gồm 16 đội có xuồng, 60 tình nguyện viên, tham số hành vi và đầu vào ML. TH2 bật thêm kênh tin cộng đồng. Mỗi cột là một lượt mô phỏng.

| Chỉ số | TH1 trước | TH2 trước | TH1 sau | TH2 sau |
|---|---:|---:|---:|---:|
| Người-phút nguy hiểm | 617.046 | 583.332 | 587.457 | 564.543 |
| Người còn nguy hiểm lúc 20h | 840 | 786 | 778 | 738 |
| Ca cứu hộ phát hiện / kích hoạt | 99/311 | 110/309 | 106/311 | 119/310 |
| Ca cứu hộ đã tiếp cận | 97 | 107 | 104 | 117 |
| Ca cứu hộ hoàn thành | 81 | 89 | 100 | 104 |
| Ca tiếp tế y tế khẩn hoàn thành | 125 | 141 | 120 | 142 |
| Ca cảnh báo hoàn thành | 137 | 145 | 72 | 81 |
| Đoạn đường đã chốt | 217 | 183 | 206 | 199 |
| Hộ được hỗ trợ kê đồ | 109 | 122 | 101 | 120 |
| Thiệt hại đồ đạc (tỷ đồng) | 111,758 | 111,541 | 111,869 | 111,673 |
| Phản hồi trung bình ở nhiệm vụ đã tới nơi (phút) | 85,54 | 124,48 | 72,70 | 105,88 |
| Nhiệm vụ chưa tới nơi, còn chờ hoặc đang đi | 19 | 109 | 10 | 78 |
| Trong đó đã quá 6 giờ kể từ khi nhận | 0 | 58 | 0 | 34 |
| Nhu cầu còn tồn tại khớp các nhiệm vụ chưa tới nơi | 7 | 80 | 7 | 62 |
| Tỷ lệ thời gian đội có xuồng làm nhiệm vụ | 94,63% | 96,54% | 96,31% | 98,48% |

## Cách đọc

- **Điều phối.** Mô hình xét hai đầu đoạn đường và ưu tiên đội bộ khi chốt đường, hủy việc trùng đã được xác nhận và ưu tiên dấu hiệu mới cùng bậc khi tuần tra. Khi xác minh tại hộ, đội cũng báo nhu cầu khẩn thứ hai cùng bậc 3. Các thay đổi áp dụng chung cho cả hai trường hợp. So sánh trước và sau phản ánh tác động gộp.
- **Phát hiện.** Trong 119 ca cứu hộ phát hiện ở TH2, 58 ca được ghi nhận đầu tiên qua tuần tra, 53 khi đội xác minh tại chỗ và 8 qua tin ML. TH1 có 64 ca qua tuần tra và 42 tại chỗ. Tin cộng đồng có thể thay đổi lộ trình nên không thể quy cả chênh lệch 13 ca cho các tin trực tiếp.
- **Tồn đọng.** Trong 112 nhiệm vụ TH2 chưa ghi giờ đến, 34 đã hủy do có xác nhận hoàn thành. Còn 78 nhiệm vụ ở trạng thái `open`, `assigned` hoặc `unreachable`. Đối chiếu theo mục tiêu và loại việc với nhu cầu đang hoạt động lúc 20h, bỏ trùng, còn 27 tiếp tế, 21 chốt đường và 14 cảnh báo. Phép đếm này chỉ xét nhiệm vụ đã tạo. Trong 738 người còn nguy hiểm ở TH2, 696 người thuộc các hộ mà mô hình chưa phát hiện nhu cầu cứu hộ.
- **Nhân lực.** Tỷ lệ bận của 16 đội có xuồng tính trên 300 khoảng ba phút mỗi đội, gồm di chuyển tới mục tiêu, xác minh, xử lý và vận chuyển. Đội có xuồng cũng có thể đi đường bộ. Sau sửa, TH2 vẫn bận hơn TH1, chờ lâu hơn và còn nhiều nhiệm vụ hơn. Cả hai hoàn thành ít ca cảnh báo hơn trước.

## Đối soát

[Bảng số liệu](dispatch_trial_comparison.csv) lưu mã phiên bản mô hình và kết quả Oracle. Khi tắt kênh cộng đồng ở TH2, cả năm tệp CSV trùng từng byte với TH1. Các số trên thuộc bản trước [lần thử phân bổ tin](report_trial.md). Thư mục `sim_logs` và tệp `run_manifest.csv` hiện lưu lần thử mới.

Hai cột `pending_active_distinct` và `boat_team_nonpatrol_pct` dùng bản chạy chẩn đoán của TH1 và TH2. Bản này ghi thêm trạng thái sau điều phối và cho năm tệp CSV trùng từng byte với lượt tương ứng. Dữ liệu nhu cầu thực chỉ dùng để đối chiếu sau chạy. Các ô trống biểu thị giá trị chưa đo. Một seed chỉ đủ kiểm tra cơ chế, chưa đủ kết luận hiệu quả chung.
