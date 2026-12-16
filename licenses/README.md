# Nguồn và giấy phép dữ liệu GIS

Các điều khoản sau áp dụng cho từng nguồn dữ liệu. Tài liệu này không cấp giấy phép chung cho mã nguồn hoặc bộ tin nhắn Figure Eight.

## Bản đồ và địa vật

© OpenStreetMap contributors. Các lớp dữ liệu dẫn xuất từ [OpenStreetMap](https://www.openstreetmap.org/copyright) được chia sẻ theo [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Dữ liệu gồm đường, mặt nước, ranh giới, vị trí công trình công cộng và các thuộc tính OSM ghép vào công trình. Dữ liệu đã được cắt theo vùng, chuyển hệ tọa độ và xử lý hình học. Mã xử lý Huế nằm trong [prepare_gis_hue.py](../src/prepare_gis_hue.py).

## Dấu chân công trình Huế

[Microsoft Global ML Building Footprints](https://github.com/microsoft/GlobalMLBuildingFootprints) được phát hành theo [CDLA-Permissive-2.0](CDLA-Permissive-2.0.txt). Hai ô Việt Nam 132213000 và 132213001 đã được lọc, đơn giản hóa và ghép thông tin OSM. Các tệp liên quan là `buildings.*` và `data/processed/buildings_footprints_hue.csv`. Giữ kèm toàn văn thỏa thuận khi chia sẻ dữ liệu Microsoft.

## Địa hình Huế

Jeff Neal và Laurence Hawker, University of Bristol, [FABDEM V1-2](https://doi.org/10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn). Dữ liệu địa hình và các bản điều chỉnh được chia sẻ theo [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Ghi nguồn, nêu thay đổi, chỉ sử dụng phi thương mại và chia sẻ bản phái sinh theo cùng điều kiện.

Ô N16E107 được chiếu sang EPSG:32648, cắt và nội suy song tuyến tính về lưới 25 m. Tệp `dem_fabdem_raw_25m.asc` lưu kết quả trước bước chỉnh lòng sông. Tệp `dem.asc` giới hạn cao độ các ô lòng sông đã xác định ở 0,50 m. Xem [metadata](../gama_project/includes/gis_metadata.json) để đối chiếu nguồn, tham số và phiên bản.

## Bản lưu Hà Nội

[Copernicus DEM GLO-30](https://doi.org/10.5270/ESA-c5d3d65) trong `data/archive_hanoi_gis/` đã được nội suy, làm trơn, điều chỉnh địa hình ngoài đê và bổ sung cao độ đê. [Điều khoản Copernicus, Điều 6(b)](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf#page=23) áp dụng cho bản điều chỉnh.

> produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

## Bản tin và kịch bản

Các bản tin là nội dung tóm lược phục vụ mô phỏng. Mỗi dòng CSV có `source_url` và `time_note`. Kênh truyền, điều kiện cắt đường, sức chứa và cách bố trí điểm trú là giả định nghiên cứu. Không dùng kết quả mô phỏng làm hướng dẫn sơ tán.
