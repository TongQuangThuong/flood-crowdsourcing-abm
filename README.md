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

### Cách đọc dữ liệu mô phỏng

- **Mực nước và thời điểm phát tin.** `flood_curve_*.csv` mô tả mực nước theo từng phút. Trong `official_bulletins_*.csv`, `issued_min` là số phút tính từ 05h. Giá trị âm biểu thị tin phát trước 05h. Cột `time_note` cho biết giờ phát nào đã được xác minh và giờ nào lấy theo thời điểm đăng bài.
- **Công trình và cụm.** `footprint_id` xác định từng công trình, còn `bld_id` liên kết công trình với cụm. Khi tra cao độ từng nhà, dùng tọa độ `x,y` gốc. Hai trường `dem_col,dem_row` trong lớp cụm chỉ vị trí ô địa hình của đa giác đại diện.
- **Đường bị cắt.** Hàm [`road_is_cut`](src/prepare_gis_hue.py) đánh dấu đường mặt đất bị cắt khi nước từ sông đã lan tới đoạn đường (`wet_lvl`) và mực nước đạt ngưỡng cắt đường (`pass_lvl`). Cầu và tràn dùng ngưỡng `pass_lvl` riêng.

## Kiểm tra dữ liệu

Dự án đã được kiểm tra với Python 3.13 và GAMA 2025.06.4. Sau khi cài các thư viện trong [requirements.txt](requirements.txt), chạy lệnh sau tại thư mục gốc của dự án.

```powershell
python -m pytest -q
```

## Tạo lại dữ liệu GIS và bộ tin tiếng Việt

Hai lệnh dưới đây lần lượt tạo lại dữ liệu GIS, đường mực nước và bản tin công khai, sau đó tạo bộ 50 tin tiếng Việt. Các tệp đầu ra hiện có sẽ bị ghi đè.

```powershell
python -m src.prepare_gis_hue
python -m src.create_vn_zeroshot
```

Lần đầu dựng GIS cần tải dữ liệu nguồn. Các lần sau dùng bản lưu cục bộ ở `data/raw/gis_cache/`. Tải lại OpenStreetMap ở thời điểm khác có thể làm thay đổi hình học và mã đối tượng.

## Nguồn dữ liệu và phạm vi sử dụng

Xem [nguồn và giấy phép GIS](licenses/README.md) cùng [thông số và giả định](gama_project/includes/gis_metadata.json). Các ngưỡng đường, sức chứa và tình huống ngập dùng cho nghiên cứu mô phỏng, không dùng làm hướng dẫn ứng phó thực địa.
