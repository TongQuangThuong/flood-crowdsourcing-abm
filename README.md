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

**Phân bổ tin trong kịch bản cơ sở**

- Mỗi trận và seed có 360 tin ứng viên, gồm 37 SOS chính và 12 SOS lặp. `onset_minute` đánh dấu lúc đạt ngưỡng vật lý. `reportable_minute` trong nhật ký là mốc sớm nhất có thể báo. GAMA vẫn kiểm tra nhu cầu thực tế ở bước quan sát và chỉ chuyển tin đã phát khi tới giờ nhận.
- Với tin chính bậc tham chiếu 3 đủ điều kiện ngay lúc 05h (SOS hoặc tiếp tế y tế khẩn), lấy mẫu đều thời điểm quan sát trong 120 phút đầu, giới hạn bởi lúc cơ hội báo kết thúc. Sau đó cộng độ trễ của kịch bản (cơ sở 6–45 phút). Đây là giả định chung cho hai trận lũ, áp dụng trước khi lọc ML. Tin lặp theo tin gốc. Các bậc thấp hơn và trường hợp bắt đầu báo được sau 05h giữ công thức cũ.
- Hộ thường có tầng trú chỉ có cơ hội báo SOS khi nước chạm hoặc vượt sàn tầng trú. Nếu không có khoảng này trong kịch bản cơ sở, Python lấy mẫu lại từ các hộ đủ điều kiện cùng bậc, không lặp hộ giữa các SOS chính. Khi thay đổi cao trình, giữ địa chỉ, tính lại mốc có thể báo và bỏ tin nếu mất cơ hội (`no_sos_window_at_offset`).
- Hộ dễ tổn thương chỉ có cơ hội được báo hộ khi có ít nhất một hộ thường trong 100 m. Khi đủ điều kiện, kể cả lúc lấy mẫu bù SOS, trọng số bằng hệ số khu vực nhân với `1 + peak_depth_m` như hộ thường. Không ấn định số lượt báo hộ. GAMA vẫn xác minh nhu cầu. Việc chọn địa chỉ theo từng dịch vụ và bậc dùng chuỗi ngẫu nhiên riêng để thay đổi trọng số không làm xáo trộn giờ lấy mẫu hoặc địa chỉ tin nhiễu.
- Mỗi tin ngoài phạm vi được gán địa điểm trước khi lọc ML. Xác suất chọn đường lấy theo tỷ lệ tin đường trong các tin có loại việc tham chiếu (22/174), còn lại chọn hộ. Lấy mẫu đều trong từng nhóm, không xét dự đoán hoặc tình trạng ngập. Đây là giả định mô phỏng. Tin nhiễu không liên kết với sự cố, kể cả khi địa chỉ trùng nhu cầu đang diễn ra.

## Kiểm chứng mô hình Pha 3

Mở [FloodCrowdsourcing.gaml](gama_project/models/FloodCrowdsourcing.gaml) bằng GAMA 2025.06.4. Dùng `Run_GUI` để xem mô phỏng hoặc `Headless_Eval` để xuất log. Khi thử lại, đặt `run_id` mới hoặc chọn `output_dir` riêng để giữ các tệp đã đối soát.

### Tìm mã theo chức năng

| Tệp | Nội dung |
|---|---|
| [FloodCrowdsourcing.gaml](gama_project/models/FloodCrowdsourcing.gaml) | Điểm chạy, khởi tạo kịch bản, nhận bản tin, thứ tự xử lý mỗi bước và hai experiment. |
| [Environment.gaml](gama_project/models/Environment.gaml) | Nạp GIS, lan ngập, đồ thị đường bộ và xuồng, sức chứa điểm trú. |
| [Household.gaml](gama_project/models/Household.gaml) | Nạp hộ dân, xác định nhu cầu, kê đồ, thiệt hại JRC, sơ tán và trạng thái an toàn. |
| [Rescue.gaml](gama_project/models/Rescue.gaml) | Gom tin, điều phối, tuần tra, xác minh tại chỗ và vận chuyển. |
| [Metrics.gaml](gama_project/models/Metrics.gaml) | Tổng hợp chỉ số theo bước và xuất từng tệp CSV. |

Để rà soát thứ tự xử lý, bắt đầu từ `init` và `reflex main_simulation_step` trong tệp chính. Chuỗi `import` một chiều đi từ `FloodCrowdsourcing` qua `Metrics`, `Rescue`, `Household` đến `Environment`. Giữ năm tệp cùng thư mục để các đường dẫn tương đối tới GIS và dữ liệu kịch bản vẫn hoạt động.

Trường `model_sha256_lf` trong [run_manifest.csv](results/run_manifest.csv) nhận diện toàn bộ mã mô hình của lượt chạy. Hàm [model_sha256_lf()](src/gama_model.py) đọc các tệp theo `import`, chuẩn hóa xuống dòng LF rồi tính SHA-256 trên tên tương đối và nội dung theo thứ tự tên tệp. Mô hình xem trước `preview.gaml` độc lập với bộ mã này.

### Đối soát kết quả

Các lượt kiểm chứng dùng `oct2025_s42_offp00_base`. TH1 nhận thông tin chính thức và quan sát thực địa. TH2 bổ sung tin được ML xử lý. Oracle dùng nhãn tham chiếu trên kênh cộng đồng và vẫn chịu độ trễ. Đối chứng kỹ thuật với `sim_mode = with_cs_ml` và `enable_crowd_channel = false` phải tạo ra cùng nội dung log với TH1.

Mỗi bước dài 3 phút. Tại mốc thời gian hiện tại, đội hoàn tất phần di chuyển hoặc xử lý của khoảng vừa qua rồi mới nhận nhiệm vụ cho khoảng kế tiếp. Mốc 20h kết thúc lượt. Thời gian phản hồi trung bình chỉ tính các nhiệm vụ đã đến nơi. Khi báo cáo, tách riêng số dòng trống `arrived_min` và số nhiệm vụ chưa tới nơi còn tồn ở trạng thái `open`, `assigned` hoặc `unreachable`.

- Hộ đã lên tầng trú còn khô được tính an toàn cả khi mất đường. Khi nước chạm sàn tầng trú, mô hình xét lại ngay. Mất một tuyến chưa đủ để kết luận nguy hiểm. Hộ thử những điểm trú khác theo thông tin đã biết và có thể tìm lại đường khi quan sát lối mở hoặc nhận cập nhật tại hiện trường.
- Đội tới nút đường gần nhà phải kiểm tra cả đoạn tiếp cận theo phương tiện. Khi hộ mắc kẹt dọc đường, tuần tra có thể báo nút dừng quan sát được trong phạm vi 100 m. Việc đội đi ngang qua nhà không tự động làm hộ nhận cảnh báo. Cảnh báo hiện trường vẫn dùng phạm vi 120 m.
- Độ sâu tại nhà và bảng ngưỡng của Pha 2 xác định nhu cầu tiềm năng. Khả năng tự thoát được đánh giá từ vị trí trên mạng đường. Đây là quy ước mô phỏng ở cấp hộ, chưa mô tả độ sâu tại từng bước chân.

**Điều phối và tuần tra**

- Phân TNV theo tỷ lệ của cấu hình 60 người. Cồn Hến, Đông Ba – Gia Hội, Phú Hội – Vỹ Dạ và Kinh thành lần lượt nhận 5%, 30%, 50% và 15%. Lấy phần nguyên, rồi chia số còn lại theo phần dư lớn nhất. Nếu bằng nhau, ưu tiên theo thứ tự trên. Mọi chế độ dùng chung cách chia và ghi số TNV từng vùng vào console lúc khởi tạo.
- Với yêu cầu chốt một đoạn đường, bộ điều phối xét hai đầu đoạn trên đồ thị tương ứng, ưu tiên đội chính thức đường bộ trước đội có xuồng. Khoảng cách thẳng giúp xếp hạng ứng viên cùng loại. Di chuyển vẫn theo mạng đường và có thể bị chặn trên đường.
- Mỗi đội chọn tối đa hai hộ mỗi bước trong 100 m dọc tuyến. Cứu hộ đứng trước tiếp tế. Trong cùng bậc, ưu tiên mục tiêu chưa báo, rồi mục tiêu chờ điều phối, sau đó mới tới mục tiêu đã có đội. Độ sâu quan sát được dùng để xếp tiếp trong từng nhóm. Đội tránh báo lại tiếp tế chỉ vì thấy nhà vẫn ngập sau lần tiếp tế đã xác nhận. Nước dâng thêm 0,30 m, dấu hiệu cần cứu hoặc báo cáo trực tiếp vẫn được xét.
- Khi có xác nhận đã thực hiện một loại việc, điều phối đối chiếu các nhiệm vụ đang chờ hoặc đang đi cùng mục tiêu, dịch vụ và vị trí hẹn. Giữ lại tin có quan sát mới hơn hoặc mức khẩn cấp cao hơn. Nhiệm vụ hủy có `status = cancelled`, mã nhiệm vụ xác nhận trong `confirmed_by`, không được tính thêm một lượt hoàn thành.
- Khi xác minh tại hộ, đội báo thêm nhu cầu có bậc cao hơn việc đang xét hoặc cùng bậc khẩn cấp 3. Nếu vừa cần tiếp tế y tế khẩn vừa cần cứu hộ, cả hai việc đều được chuyển về điều phối, kể cả khi đội tại chỗ phải giao lại nhiệm vụ.

**Thử nghiệm chuẩn bị trước ngập ở Pha 3**

- Hộ nhận cảnh báo cụ thể bắt đầu đợi 3–18 phút theo thuộc tính có sẵn. Nhóm chần chừ (giả định 10%) chỉ bắt đầu đợi khi thấy nước trong nhà. Nước vào giữa lúc đợi không đặt lại đồng hồ. Hộ có thể trú trên cao, sơ tán hoặc được cứu trong lúc chờ. Thời gian kê đồ chỉ tính từ khoảng 3 phút kế tiếp sau mốc sẵn sàng.
- Giả định hộ 1–2 người hoặc có thành viên dễ tổn thương có thể nhờ một đội đường bộ khi được cảnh báo tại chỗ trong phạm vi 120 m hoặc khi đang chuẩn bị và gặp đội tuần tra trong phạm vi 100 m dọc tuyến. Một hộ nhận tối đa một lượt hỗ trợ trực tiếp. Đội nhận việc sau điều phối thông thường, di chuyển theo mạng đường và có thể được điều đi làm nhiệm vụ bậc 3. TNV vẫn áp dụng xác suất nhận việc. Lượt này được ghi riêng ở hộ, không tạo tin ML hay hoàn thành thay cho nhiệm vụ tiếp tế.
- Hộ tự kê được 0,8 điểm phần trăm giá trị đồ đạc mỗi phút hữu ích. Hỗ trợ trực tiếp và tiếp tế bậc 2 cùng dùng giới hạn 12 phút cộng thêm 0,5 điểm phần trăm mỗi phút thực sự cùng làm. Dừng khi đạt 40%, nước trên sàn vượt 0,15 m hoặc phải ưu tiên an toàn. Đây là các giả định thử nghiệm chung cho TH1 và TH2.

[Bảng so sánh thử nghiệm](results/packing_trial_comparison.csv) ghép TH1 và TH2 theo từng cấu hình trên cùng seed 42. `original` dùng log đã lưu của phiên bản trước. Trong `Headless_Eval`, cấu hình `reaction` dùng thời gian phản ứng mới, `CONTENT_PREP_RATE_PER_MIN = 0.01` và `enable_local_packing = false`. Cấu hình `reaction_slower` giảm tốc độ về `0.008`. Cấu hình mặc định `reaction_slower_local` bật thêm hỗ trợ tại chỗ. Mỗi thay đổi có thể làm đổi cả lộ trình, lịch cứu hộ và thời điểm sơ tán. Các chênh lệch giữa hai cấu hình liên tiếp phụ thuộc thứ tự thử.

| Tệp trong [results/sim_logs](results/sim_logs/) | Nội dung cần đối chiếu |
|---|---|
| `timeseries.csv` | 301 mốc của 300 khoảng. Tổng người-phút dùng số người nguy hiểm ở đầu từng khoảng. |
| `missions.csv` | Một dòng mỗi nhiệm vụ. `first_arrival_team_id`, `first_arrival_site` và `first_road_end` (u/v nếu là đoạn đường) đi với `arrived_min`. `last_arrived_min` ghi lần đến gần nhất, `last_observed_min` ghi quan sát mới nhất trong nhóm tin. `completed_min` là giờ kết thúc, gồm cả trường hợp hủy. |
| `incident_log.csv` | Một dòng mỗi ca tiềm năng. `onset_minute` là mốc đầu vào. `activated_min`, `detected_min`, `reached_min`, `resolved_min` ghi lần đầu tương ứng trong mô phỏng. Ô trống nghĩa là chưa xảy ra. Dùng `activated_min` làm mốc tính thời gian phát hiện và tính riêng các ca chưa được tiếp cận. |
| `household_log.csv` | Trạng thái, thời điểm nhận biết, cảnh báo, sẵn sàng (`reacted_min`), bắt đầu kê (`first_packing_min`) và người-phút từng hộ. `local_*` ghi nguồn tiếp xúc, nhiệm vụ cảnh báo nếu có, đội, mốc nhận việc, đến nhà và kết thúc. `assisted_packing_min` nằm trong `packing_min`, bằng `local_assisted_min` cộng số phút kê cùng đội tiếp tế trong `incident_log.csv`. |
| `zone_summary.csv` | Tổng hợp theo vùng cư trú gốc và vùng của đoạn đường. |

Các log hiện tại thuộc [lần kiểm tra lịch tin khẩn, báo hộ và phân bổ TNV](results/initial_reporting_trial.md). [Bảng đối chiếu](results/initial_reporting_comparison.csv) ghi cả hai trận lũ ở seed 42. Xem thêm các lần thử trước về [phân bổ SOS và tin nhiễu](results/report_trial.md) và [điều phối](results/dispatch_trial.md). Một seed chưa đủ để kết luận hiệu quả của kênh cộng đồng.

## Thực nghiệm và phân tích Pha 4

Mô hình so sánh TH1 (tin chính thức và phát hiện tại chỗ) với TH2 (bổ sung tin cộng đồng qua ML). Hai bên dùng cùng dân cư, diễn biến ngập, lực lượng và quy tắc điều phối trong từng cặp. Oracle là đối chứng phụ, dùng nhãn tham chiếu cho tin thực sự tới với cùng cơ hội báo và độ trễ.

[Manifest](results/run_manifest_phase4.csv) ghi **118 lượt** chạy tuần tự bằng GAMA 2025.06.4 Headless, với mã mô hình `0f412f7d3b9e5f400d40941597a34b0d7dcca112798484c802d7e8573000c22d`.

- **30 lượt cơ sở** gồm 10 cặp TH1–TH2 và 10 lượt Oracle trên hai trận lũ, mỗi trận dùng 5 seed (42, 102, 202, 302, 402). Cấu hình cơ sở có 40 đội chính thức, 60 TNV và xác suất TNV nhận việc 0,80.
- **88 lượt độ nhạy** trên `oct2025` thay đổi từng yếu tố. Cao trình ±0,30 m (12 lượt) và độ trễ nhanh/chậm (6 lượt TH2) dùng 3 seed đầu. Quân số TNV (0, 30, 100, 140, tổng 40 lượt) và xác suất nhận việc (0,4, 0,6, 1,0, tổng 30 lượt) dùng đủ 5 seed. Mỗi trục dùng lại mốc cơ sở cùng tập seed. TH1 không nhận tin cộng đồng nên dùng lại lượt cơ sở khi thay đổi độ trễ.

### Kết quả mô phỏng cơ sở

Tổng người-phút cô lập nguy hiểm trong 15 giờ được trình bày theo trung bình ± độ lệch chuẩn mẫu. Mức giảm bằng TH1 trừ TH2. Tỷ lệ giảm là trung bình của các tỷ lệ tính riêng trên từng cặp với TH1 làm mẫu số. Seed 42 đã được dùng để kiểm chứng và điều chỉnh cơ chế ở Pha 3, nên bảng cũng báo kết quả khi loại seed này.

| Kịch bản | TH1 | TH2 | Mức giảm qua 5 cặp | Mức giảm khi bỏ seed 42 | TH1 − Oracle (5 cặp) |
|---|---:|---:|---:|---:|---:|
| 27/10/2025 | 561.256 ± 34.162 | 533.857 ± 31.799 | 27.399 ± 13.747 (4,85%) | 23.711 (4,27%) | 35.852 (6,38%) |
| 15/11/2023 | 624.095 ± 43.682 | 607.484 ± 38.556 | 16.612 ± 8.023 (2,62%) | 14.226 (2,22%) | 26.922 (4,36%) |

- TH2 giảm người-phút nguy hiểm ở cả [10 cặp cơ sở](results/phase4/paired_baseline_diffs.csv). Số người còn nguy hiểm lúc 20h giảm ở 8/10 cặp. Số nhiệm vụ tồn chưa tới nơi trung bình tăng từ 45,8 lên 141,0 trong kịch bản 2025 và từ 25,6 lên 60,0 trong kịch bản 2023. Thời gian phản hồi trung bình của các nhiệm vụ đã đến nơi cũng tăng, lần lượt từ 90,7 lên 110,8 phút và từ 69,7 lên 128,3 phút. Một hộ có thể có nhiều nhiệm vụ và có cả nhiệm vụ hướng tới đoạn đường.
- Thiệt hại kết cấu trùng nhau ở 301 mốc của từng bộ TH1, TH2 và Oracle. Chênh lệch thiệt hại trung bình TH1 trừ TH2 của mẫu 1.000 hộ là 0,221 tỷ đồng (0,060%) năm 2025 và 0,011 tỷ đồng (0,005%) năm 2023, tính theo giá quý IV/2025.
- Khi không có TNV, TH2 có thêm trung bình 1.961 người-phút nguy hiểm (0,38%). Chưa thể quy riêng chênh lệch này cho tin nhiễu hay sai phân loại. Trong các mức quân số đã thử, 60 TNV có mức giảm tương đối trung bình lớn nhất (4,85%). Ở xác suất nhận việc 0,6, TH2 cải thiện ở 3/5 seed. Với các mức cao trình và độ trễ đã thử, mức giảm trung bình dao động từ 3,67% đến 6,57% trên 3 seed.

### Kiểm tra và tái lập

Có thể xem [9 bảng CSV và tóm tắt JSON](results/phase4/) cùng [8 hình 300 DPI](results/figures/) và chạy `python -m pytest -q` ngay sau khi cài môi trường. Kho Git không kèm 590 CSV thô trong `results/sim_logs_phase4/`. Hai lệnh kiểm tra log và phân tích bên dưới cần các tệp này. Khi cần tái lập trên máy mới, hãy chạy ma trận trong bản sao riêng vì chương trình cập nhật manifest và các tệp tổng hợp.

[Chương trình chạy](src/run_gama_batch.py) kiểm tra phiên bản mô hình, đầu vào và 5 CSV mỗi lượt. Cặp tháng 10/2025 seed 42 khớp 10/10 CSV kiểm chứng Pha 3 sau khi chuẩn hóa xuống dòng. Năm bộ đếm tin được tái dựng từ `missions.csv`, luồng tin và `report_links.csv`, kể cả tin gộp vào nhiệm vụ do nguồn khác tạo. Manifest ghi `counters_source=csv_reconstructed`. [Chương trình phân tích](src/analyze_simulation.py) ghép cặp theo trận, seed và cấu hình.

```powershell
# Chỉ xem kế hoạch chạy và các lượt có thể dùng lại
python -m src.run_gama_batch --group all --resume --dry-run

# Tạo log còn thiếu bằng GAMA 2025.06.4. Bỏ qua bước này nếu đã có đủ log.
python -m src.run_gama_batch --group all --resume --workers 1 --memory 4096m

# Đối soát 118 lượt và cặp kiểm chứng Pha 3
python -m src.run_gama_batch --group all --verify-only --verify-phase3

# Tạo lại bảng và hình từ log đã kiểm tra
python -m src.analyze_simulation
```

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
