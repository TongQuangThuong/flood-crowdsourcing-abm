# Thử nghiệm phản ứng và hỗ trợ kê đồ trước Pha 4

Kịch bản lũ ngày 27/10/2025 tại Huế, từ 05h đến 20h, seed 42. Mỗi cặp dùng cùng 1.000 hộ, 3.656 người, 40 đội chính thức và 60 tình nguyện viên. TH2 bổ sung kênh báo cáo cộng đồng qua ML. Các con số dưới đây là kết quả mô phỏng của một seed.

## Kết quả theo từng thay đổi

Mức giảm người-phút tính bằng (TH1 − TH2) / TH1. Cột cuối là thiệt hại đồ đạc TH1 trừ TH2 tính theo triệu đồng trong mẫu.

| Cấu hình | Người-phút nguy hiểm TH1 | Người-phút nguy hiểm TH2 | Mức giảm | Chênh lệch thiệt hại đồ đạc |
|---|---:|---:|---:|---:|
| Trước điều chỉnh | 568.311 | 549.885 | 3,24% | 20,104 |
| Áp dụng độ trễ phản ứng kể cả khi nước vào nhà | 591.321 | 576.294 | 2,54% | 108,029 |
| Thêm giảm tốc độ tự kê từ 1 xuống 0,8 điểm phần trăm/phút | 594.144 | 588.387 | 0,97% | 148,262 |
| Thêm hỗ trợ tại chỗ | 617.046 | 583.332 | 5,46% | 216,558 |

Khi bật hỗ trợ tại chỗ ở tốc độ 0,8, thiệt hại đồ đạc giảm ở cả TH1 (279,646 triệu đồng) và TH2 (347,942 triệu đồng). Người-phút nguy hiểm tăng 22.902 ở TH1 và giảm 5.055 ở TH2. Khoảng cách giữa hai trường hợp tăng chủ yếu do TH1 xấu đi. Cần xét thêm lịch điều đội và thời điểm tự sơ tán khi diễn giải. So với phiên bản ban đầu, cả hai trường hợp đều có người-phút nguy hiểm và thiệt hại đồ đạc cao hơn.

## Đọc kết quả ở cấu hình mới

- TH1 hoàn thành 81 ca cứu hộ trên 311 nhu cầu đã kích hoạt. TH2 hoàn thành 89 trên 309. Đến 20h, lần lượt 840 và 786 người còn nguy hiểm.
- Trong 109 hộ được hỗ trợ kê đồ ở TH1, 106 hộ gặp đội tuần tra và 3 hộ nhờ tại buổi cảnh báo. Trong 122 hộ ở TH2, 115 hộ gặp đội tuần tra, 6 hộ nhờ tại buổi cảnh báo và 1 hộ được hỗ trợ khi tiếp tế. Chỉ 1 trong 6 hộ nhờ tại buổi cảnh báo gắn trực tiếp với nhiệm vụ có nguồn `crowd_ml`. Tin cộng đồng còn có thể thay đổi lịch tuần tra và thời điểm hộ tự chuẩn bị.
- Ví dụ hộ `HH_0336` ở Phú Hội – Vỹ Dạ. TH2 hoàn tất cảnh báo từ tin `REP_0317` lúc 06h42, hộ sẵn sàng lúc 06h51 và tự kê được 40% giá trị đồ đạc. TH1 ghi nhận cảnh báo lúc 07h36 khi nước vào nhà, hộ sẵn sàng lúc 07h45 và tự kê được 24%. Cả hai lượt đều không có ai hỗ trợ hộ này.
- Thời gian phản hồi trung bình của các nhiệm vụ đã tới nơi là 85,54 phút ở TH1 và 124,48 phút ở TH2. Số nhiệm vụ chưa tới nơi lần lượt là 19/1.054 và 109/1.191. Riêng nhóm yêu cầu cứu hộ có 9 và 2 nhiệm vụ chưa tới nơi. Mỗi nhiệm vụ có thể liên quan đến một ca đã được đội khác xử lý.

Xem [số liệu từng lượt](packing_trial_comparison.csv) và [quy ước và cấu hình](../README.md#đối-soát-kết-quả). Đây là kết quả trước [lần thử điều phối](dispatch_trial.md) và [lần thử phân bổ tin](report_trial.md). Các thay đổi được thử lần lượt nên chênh lệch phụ thuộc thứ tự thử. Chưa thể khái quát cho các seed hoặc trận lũ khác.
