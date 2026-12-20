# Mô phỏng lũ và dữ liệu cộng đồng tại Huế

Đồ án nghiên cứu vai trò của tin báo cộng đồng trong quản lý lũ lụt tại Huế, tập trung vào thời gian người dân bị cô lập trong điều kiện nguy hiểm, khả năng sơ tán và thiệt hại tài sản.

Bản đồ GAMA cho phép thay đổi mực nước tại trạm Kim Long để xem nước lan từ sông vào khu dân cư, theo dõi số cụm công trình bị ngập và xác định các đoạn đường bị cắt.

![Khu vực nghiên cứu và các mốc ngập tại Huế](results/figures/gis_00_hue_study_area_overview.png)

## Xem bản đồ trong GAMA

1. Nhập thư mục [gama_project](gama_project/) vào GAMA. Các lớp GIS đã có sẵn trong [includes](gama_project/includes/).
2. Mở [preview.gaml](gama_project/models/preview.gaml) và chạy `Preview_Hue_Map`.
3. Chỉnh mực nước Kim Long. Có thể thử lần lượt 2,00 m, 3,50 m, 4,30 m và 5,05 m để so sánh phạm vi ngập. Chọn 0 để tắt hiển thị ngập.

## Dữ liệu

| Nhóm | Nội dung |
|---|---|
| [Địa hình và hạ tầng](gama_project/includes/) | Lưới cao độ 25 m, sông và mặt nước, 1.806 đoạn đường và 6 điểm trú giả lập. |
| [Công trình](data/processed/buildings_footprints_hue.csv) | 18.666 công trình được gom thành 2.969 cụm theo ô 50 m. Mỗi cụm có chênh lệch cao độ tối đa 1,20 m. |
| [Mực nước và bản tin](data/gama_inputs/) | Hai trận lũ ngày 15/11/2023 và 27/10/2025. Mỗi trận có 901 mốc mực nước từ 05h đến 20h, kèm lần lượt 6 và 8 bản tin. |
| [Tin nhắn Figure Eight](data/processed/) | 25.891 tin đã làm sạch, gán nhãn theo 5 nhóm và chia thành các tập huấn luyện, xác thực và kiểm thử. |
| [Tin nhắn tiếng Việt](data/raw/vn_hue_zeroshot_50.csv) | 50 tin giả lập theo bối cảnh Huế, mỗi nhóm 10 tin. |
| [Kết quả phân loại](results/ml/) | So sánh năm mô hình, dự đoán đã khóa và đánh giá bậc ưu tiên. |
| [Kịch bản và thống kê tin báo](results/event_audit/scenarios_summary.csv) | 10 cấu hình cơ sở và 12 cấu hình kiểm tra độ nhạy. Mỗi cấu hình có 1.000 hộ, 3.656 người và 360 tin ứng viên trước khi lọc. |

### Cách đọc dữ liệu mô phỏng

- **Mực nước và thời điểm phát tin.** `flood_curve_*.csv` mô tả mực nước theo từng phút. Trong `official_bulletins_*.csv`, `issued_min` là số phút tính từ 05h. Giá trị âm biểu thị tin phát trước 05h. Cột `time_note` cho biết giờ phát nào đã được xác minh và giờ nào lấy theo thời điểm đăng bài.
- **Công trình và cụm.** `footprint_id` xác định từng công trình, còn `bld_id` liên kết công trình với cụm. Khi tra cao độ từng nhà, dùng tọa độ `x,y` gốc. Hai trường `dem_col,dem_row` trong lớp cụm chỉ vị trí ô địa hình của đa giác đại diện.
- **Đường bị cắt.** Hàm [`road_is_cut`](src/prepare_gis_hue.py) đánh dấu đường mặt đất bị cắt khi nước từ sông đã lan tới đoạn đường (`wet_lvl`) và mực nước đạt ngưỡng cắt đường (`pass_lvl`). Cầu và tràn dùng ngưỡng `pass_lvl` riêng.

### Mô hình phân loại và tin báo

XLM-R được chọn theo [F1-macro trên tập xác thực](results/ml/val_comparison.csv). Trên [tập kiểm thử](results/ml/test_comparison.csv), F1-macro đạt 0,6891 và F1-weighted đạt 0,7483. Trong 750 tin khẩn tham chiếu, hệ thống xếp 432 tin vào bậc 3, gồm 412 tin đúng cả loại việc. [Bảng đánh giá bậc ưu tiên](results/ml/triage_metrics.csv) tách riêng cứu hộ và tiếp tế y tế. Các kết quả này đo trên Figure Eight, còn 50 tin tiếng Việt chỉ dùng kiểm tra bổ sung.

Trong mỗi thư mục kịch bản ở [data/gama_inputs](data/gama_inputs/) có năm tệp được sao chép sang [gama_project/includes](gama_project/includes/).

| Tệp | Cách dùng |
|---|---|
| `households.csv` | Dân cư và đặc điểm nhà ở dùng chung cho các chế độ. |
| `incidents.csv` | Các nhu cầu tiềm năng của môi trường. Bậc y tế được lấy mẫu theo tỷ lệ trong tập huấn luyện và giữ cố định theo trận, seed và hộ. |
| `report_links.csv` | Riêng môi trường dùng để kiểm tra ca gốc lúc quan sát. Mã ca trống biểu thị tin nhiễu. |
| `crowd_events_ml.csv` | Luồng tin theo dự đoán ML, bàn giao cho bộ điều phối khi đến giờ nhận. |
| `crowd_events_oracle.csv` | Luồng đối chứng dùng loại việc và bậc tham chiếu. |

[Nhật ký đối chiếu](results/event_audit/) lưu cả các tin bị lọc. Một tin sai nhãn có thể trùng với nhu cầu khác tại cùng địa chỉ. Số tin sai, số chuyến đi không tìm thấy nhu cầu và số ca hoàn thành cần được tính riêng. [Quy tắc Python](src/event_rules.py) mô tả cách kiểm tra lúc phát tin và lúc đến hiện trường. Bản xem trước GAMA hiện chỉ hiển thị bản đồ.

## Kiểm tra dữ liệu

Dự án đã được kiểm tra với Python 3.13 và GAMA 2025.06.4. Sau khi cài các thư viện trong [requirements.txt](requirements.txt), chạy lệnh sau tại thư mục gốc của dự án.

```powershell
python -m pytest -q
```

Để sinh lại và đồng bộ 22 bộ đầu vào từ [dự đoán đã khóa](data/processed/test_predictions_best.csv), chạy lệnh dưới đây. Lệnh ghi đè các bộ đầu vào và nhật ký tương ứng. Chương trình kiểm tra SHA-256 của tệp dự đoán trong [best_model.json](results/ml/best_model.json) trước khi sinh dữ liệu.

```powershell
python -m src.generate_gama_events
```

Trọng số XLM-R trong `models/xlm_roberta_best/` được lưu ngoài Git. Khi thiếu thư mục này, chỉ kiểm thử checkpoint cục bộ được bỏ qua. Nếu cần đánh giá lại toàn bộ mô hình, cài PyTorch theo [requirements.txt](requirements.txt) và khôi phục đúng checkpoint đã lưu. Huấn luyện lại có thể tạo trọng số khác.

## Tạo lại dữ liệu GIS và bộ tin tiếng Việt

Hai lệnh dưới đây lần lượt tạo lại dữ liệu GIS, đường mực nước và bản tin công khai, sau đó tạo bộ 50 tin tiếng Việt. Các tệp đầu ra hiện có sẽ bị ghi đè.

```powershell
python -m src.prepare_gis_hue
python -m src.create_vn_zeroshot
```

Lần đầu dựng GIS cần tải dữ liệu nguồn. Các lần sau dùng bản lưu cục bộ ở `data/raw/gis_cache/`. Tải lại OpenStreetMap ở thời điểm khác có thể làm thay đổi hình học và mã đối tượng.

## Nguồn dữ liệu và phạm vi sử dụng

Xem [nguồn và giấy phép GIS](licenses/README.md) cùng [thông số và giả định](gama_project/includes/gis_metadata.json). Các ngưỡng đường, sức chứa và tình huống ngập dùng cho nghiên cứu mô phỏng, không dùng làm hướng dẫn ứng phó thực địa.
