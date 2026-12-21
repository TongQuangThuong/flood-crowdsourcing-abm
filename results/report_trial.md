# Thử nghiệm phân bổ tin trước Pha 4

Trong kịch bản `oct2025_s42_offp00_base`, TH2 sau cả hai thay đổi giảm **43.212 người-phút nguy hiểm (7,36%)** và còn ít hơn **73 người nguy hiểm lúc 20h** so với TH1. Đổi riêng vị trí tin nhiễu làm kết quả người-phút xấu đi so với TH2 cũ. Kết quả của một seed dùng để kiểm tra cơ chế.

## So sánh từng thay đổi

| Chỉ số | TH1 | TH2 cũ | Chỉ đổi SOS | Chỉ đổi vị trí tin nhiễu | Đổi cả hai |
|---|---:|---:|---:|---:|---:|
| Người-phút nguy hiểm | 587.457 | 564.543 | 560.202 | 574.671 | 544.245 |
| Người còn nguy hiểm lúc 20h | 778 | 738 | 735 | 770 | 705 |
| Ca cứu hộ được phát hiện | 106 | 119 | 112 | 103 | 117 |
| Ca phát hiện đầu tiên nhờ SOS đúng loại | 0 | 8 | 16 | 8 | 16 |
| Ca cứu hộ hoàn thành | 100 | 104 | 105 | 95 | 112 |
| Tin cộng đồng đã tới điều phối | 0 | 156 | 172 | 156 | 172 |
| Chuyến xác minh không có việc, mọi nguồn | 17 | 49 | 45 | 25 | 31 |
| Nhiệm vụ chưa tới nơi, còn chờ hoặc đang đi | 10 | 78 | 114 | 91 | 148 |
| Trong đó chờ quá 6 giờ từ lúc nhận | 0 | 34 | 55 | 39 | 85 |

Giữ nguyên bản GAMA, 1.000 hộ, lực lượng, vật lý ngập, 360 tin ứng viên, nhãn dự đoán và quy tắc trễ. Hai lượt thử riêng dùng cùng các tin ML. Lượt chỉ đổi SOS dùng địa điểm tin nhiễu cũ và liên kết tin–ca mới. Lượt chỉ đổi vị trí tin nhiễu dùng liên kết cũ. Thay đổi nguồn tin có thể làm đổi tuyến đi và thời điểm tuần tra. Không cộng hai chênh lệch riêng để dự báo kết quả kết hợp.

## Kiểm tra cơ chế

- **Đầu vào.** Trên 10 cấu hình cơ sở, 187/370 lượt hộ được gán SOS chính trước sửa có tầng trú cao hơn mặt nước lúc quan sát. Sau sửa, cả 370 lượt đều có cơ hội báo phù hợp, gồm hai trường hợp nước đã chạm tầng trú. Đây là điều kiện có thể báo. GAMA vẫn kiểm tra sự cố ở thời điểm quan sát. Trong 22 bộ dữ liệu có một tin mất cơ hội khi hạ cao trình nước 0,30 m ở seed 102.
- **SOS ở seed 42.** Trong 37 hộ có SOS chính, số hộ phát sinh nhu cầu tăng từ 15 lên 31. Số hộ có SOS đúng loại tới điều phối tăng từ 9 lên 17. Trong 17 ca được kênh cộng đồng phát hiện đầu tiên ở bản mới, 16 ca bắt đầu từ SOS đúng loại. Ca còn lại ở `HH_0276` được phát hiện do `REP_0132`, một tin nhiễu mà ML xếp nhầm thành cứu hộ. Đây vẫn là lỗi phân loại.
- **Tin dương tính giả (FP).** Vẫn có 446 tin FP trong 10 bộ cơ sở. Với seed 42, cả 32 tin FP tới điều phối ở cả hai phiên bản. Trước sửa, 29 chuyến xác minh không có việc. Sau sửa, 11 chuyến không có việc, 15 nhiệm vụ vẫn chờ, 2 đã hủy và 4 đã hoàn thành một việc tại địa điểm. Số chuyến không có việc giảm một phần vì đội chưa đến nơi.
- **Tồn đọng.** 148 nhiệm vụ chưa tới nơi gồm 68 tiếp tế, 57 chốt đường, 22 cảnh báo và 1 cứu hộ. Đếm nhiệm vụ có `arrived_min` trống và trạng thái `open`, `assigned` hoặc `unreachable`. Một hộ có thể gắn với nhiều nhiệm vụ. Trong 705 người còn nguy hiểm, 689 người thuộc các hộ chưa được phát hiện nhu cầu cứu hộ.

[Bảng chi tiết](report_trial_comparison.csv) có cả Oracle và mã kiểm tra tệp đầu vào. Khi tắt kênh cộng đồng, cả năm CSV trùng từng byte với TH1. TH1 cũng trùng bản trước sửa. [Log GAMA](sim_logs/) và [thông tin lượt chạy](run_manifest.csv) hiện thuộc [lần thử tiếp theo](initial_reporting_trial.md). Xem thêm [kết quả trước thử nghiệm](dispatch_trial.md).
