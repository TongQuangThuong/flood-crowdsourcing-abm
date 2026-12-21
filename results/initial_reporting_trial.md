# Kiểm tra lịch tin khẩn, hàng xóm báo hộ và phân bổ TNV

GAMA 2025.06.4, seed 42, cao trình gốc, trễ cơ sở, 40 đội chính thức và 60 TNV. [Bảng đối chiếu](initial_reporting_comparison.csv) ghi từng lượt và mã kiểm tra tệp.

## Tải đầu kỳ của lũ tháng 11/2023

Giữ cùng 37 tin chính bậc 3 đủ điều kiện báo từ 05h, cùng địa chỉ, tin nhiễu, dự đoán và độ trễ 6–45 phút. Chỉ đổi thời điểm quan sát của các tin này. Tin lặp đi theo tin gốc.

| Lịch quan sát | Tin trong 37 tin dự kiến đến trước hoặc đúng 05h45 | Nhiệm vụ từ cộng đồng đến 05h45 | Đỉnh trong 15 phút | Tổng nhiệm vụ đến 05h45 |
|---|---:|---:|---:|---:|
| Lịch cũ, có thể kéo dài 11 giờ | 5 | 17 | 13 | 257 |
| Đồng loạt lúc 05h, giả định đối chứng | 37 | 46 | 27 | 281 |
| Lịch mới, rải trong 05h–07h | 6 | 18 | 14 | 258 |

Đếm nhiệm vụ theo `created_min` trong GAMA. Đỉnh tính riêng kênh cộng đồng ở ba khoảng kết thúc lúc 05h15, 05h30 và 05h45. Số nhiệm vụ gồm mọi bậc sau kiểm tra tình trạng, lọc ML và gộp tin. Trong 15 phút đầu của lịch mới, 158/169 nhiệm vụ do tuần tra, 9 do xác minh hiện trường, 1 do bản tin chính thức và 1 do cộng đồng.

Trên **5 seed đầu vào** của lũ 2023, 33/202 tin khẩn chính đủ điều kiện từ 05h dự kiến tới trong 45 phút đầu. Với cùng địa chỉ, lịch cũ có 109/202 tin tới sau 08h. Theo lịch mới, cả 202 tin tới muộn nhất lúc 07h45. Khoảng 120 phút là giả định chung cho hai trận, chưa hiệu chỉnh từ dữ liệu thực địa.

## Kết quả GAMA ở seed 42

| Trận lũ | Người-phút nguy hiểm TH1 | TH2 phiên bản trước | TH2 mới | TH2 mới so với TH1 | Người còn nguy hiểm lúc 20h, TH1 → TH2 mới |
|---|---:|---:|---:|---:|---:|
| 11/2023 | 619.611 | 598.476 | 593.457 | −4,22% | 540 → 484 |
| 10/2025 | 587.457 | 544.245 | 545.304 | −7,18% | 778 → 709 |

Khi thay trọng số, số lượt rút ngẫu nhiên có thể đổi. Phiên bản mới tách chuỗi chọn địa chỉ theo dịch vụ và bậc. Cùng seed vẫn cho mẫu địa chỉ khác phiên bản trước (`previous`). Dùng các dòng sau trong CSV để đối chiếu từng thay đổi trên cùng cách lấy mẫu.

| Dòng TH2 | Trọng số báo hộ | Lịch tin khẩn đầu kỳ |
|---|---|---|
| `paired_old` | Quy tắc cũ | Cũ |
| `new_weight_only` | Theo vùng và độ sâu | Cũ |
| `updated` | Theo vùng và độ sâu | 120 phút |
| `all_at_05` | Theo vùng và độ sâu | Đồng loạt, chỉ thử cho 2023 |

Riêng thay lịch từ `new_weight_only` sang `updated` làm tăng 5.466 người-phút nguy hiểm năm 2023 và giảm 10.443 năm 2025. Lịch mới hạn chế tin quá muộn và tránh phát đồng loạt. Một seed chưa đủ để kết luận tác động đến hiệu quả cứu hộ.

## Kiểm tra báo hộ và lực lượng

- Trên 10 cấu hình cơ sở với cùng cách lấy mẫu, số tin chính do hàng xóm báo hộ tăng từ 4 lên 26, trong đó SOS tăng từ 2 lên 13. Đây là cơ hội báo trước khi chạy GAMA. Ở seed 42, cả hai trận đều không có SOS chính do hàng xóm báo hộ. Đổi trọng số còn làm thay đổi các địa chỉ khác trong mẫu.
- GAMA ghi nhận TNV thực tế theo thứ tự Cồn Hến, Đông Ba – Gia Hội, Phú Hội – Vỹ Dạ, Kinh thành. Với 0, 30, 60, 100 và 140 TNV, lần lượt thu được `0/0/0/0`, `2/9/15/4`, `3/18/30/9`, `5/30/50/15` và `7/42/70/21`. Đây là kiểm tra khởi tạo. Các lượt đầy đủ đều dùng 60 TNV.
- Giữ nguyên hộ, sự cố vật lý, tin nguồn và dự đoán ML trong 22 cấu hình. Năm CSV của TH1 từng trận trùng từng byte với bản trước. Tắt kênh cộng đồng ở TH2 năm 2025 cũng tái tạo đủ năm CSV của TH1. [Log lưu trong kho](sim_logs/) và [manifest](run_manifest.csv) gồm bốn lượt kiểm chứng tháng 10/2025.
