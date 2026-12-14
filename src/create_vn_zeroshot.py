"""Generate the balanced 50-sentence Vietnamese zero-shot evaluation set.

Focuses on the Red River riparian corridor (Phuc Xa, Phuc Tan, Chuong Duong Do,
Bai Giua — now Hong Ha ward, Hanoi) modeled on September 2024 Typhoon Yagi
flood reports. Strictly held out for zero-shot evaluation of xlm-roberta-base;
never used for training or hyperparameter tuning.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from src.config import (
    LABEL_NAMES,
    VN_ZEROSHOT_PATH,
    VN_ZEROSHOT_PER_CLASS,
    VN_ZEROSHOT_TOTAL,
    ensure_directories,
)

# Columns: (text_raw, true_label, true_priority, note)
VN_SAMPLES: list[tuple[str, str, int, str]] = [
    # ------------------------------------------------------------------
    # 1. help_shelter (10 rows, priority = 3)
    # ------------------------------------------------------------------
    (
        "Cứu gấp! Nhà em ở ngõ 76 An Dương, Phúc Xá nước ngập quá ngực, có bà cụ 82 tuổi không tự di chuyển được, cần xuồng cứu hộ đón ngay!",
        "help_shelter",
        3,
        "Người già mắc kẹt tại Phúc Xá cần xuồng sơ tán",
    ),
    (
        "Gia đình 4 người gồm 2 trẻ nhỏ đang kẹt trên gác xép số 18 phố Nghĩa Dũng, nước sông Hồng lên rất nhanh, xin đội cứu nạn hỗ trợ sơ tán khẩn cấp.",
        "help_shelter",
        3,
        "Trẻ nhỏ mắc kẹt trên gác xép cần cứu hộ",
    ),
    (
        "Có 3 công nhân thuê trọ ở khu bãi giữa sông Hồng dưới chân cầu Long Biên bị cô lập hoàn toàn từ đêm qua, cần ca nô vào đưa ra khỏi vùng ngập.",
        "help_shelter",
        3,
        "Cô lập tại bãi giữa cần ca nô giải cứu",
    ),
    (
        "Khẩn cấp khu vực Phúc Tân: dãy nhà trọ cuối đường Hồng Hà ngập gần chạm mái tầng 1, khoảng 10 sinh viên đang chờ thuyền đưa tới điểm tránh trú an toàn.",
        "help_shelter",
        3,
        "Nhóm sinh viên cần sơ tán tới nơi trú ẩn",
    ),
    (
        "Anh Tuấn làm nghề bốc vác ở bến Chương Dương Độ mất liên lạc hơn 4 tiếng từ lúc đi buộc lại thuyền, gia đình rất lo lắng nhờ lực lượng tìm kiếm hỗ trợ.",
        "help_shelter",
        3,
        "Tin báo người mất tích khi tránh lũ",
    ),
    (
        "Nhà mình ở ngõ 124 Phúc Xá bị ngập sâu, bố mình mới mổ chân không lội nước được, cần tình nguyện viên mang cáng và áo phao hỗ trợ đưa vào trong đê.",
        "help_shelter",
        3,
        "Người hạn chế vận động cần hỗ trợ sơ tán",
    ),
    (
        "Ai biết điểm trường học nào trong đê Yên Phụ còn nhận người dân di dời không? Nhà em 6 người ở Tân Ấp vừa chạy lũ lên, chưa có chỗ ngủ qua đêm.",
        "help_shelter",
        3,
        "Hộ dân chạy lũ cần bố trí nơi trú ẩn",
    ),
    (
        "Cứu hộ ơi, phố Vọng Hà đoạn gần bờ sông có cụ ông sống một mình bị nước tràn vào giường, cửa sắt kẹt không mở nổi, mong phường cho người tới gấp.",
        "help_shelter",
        3,
        "Người cao tuổi sống đơn thân mắc kẹt",
    ),
    (
        "Hộ gia đình ven bãi Chương Dương Độ đang phải leo lên mái tôn vẫy đèn pin cầu cứu vì nước dâng xiết quanh nhà, tọa độ sát bãi xe cũ.",
        "help_shelter",
        3,
        "Người dân trên mái nhà cầu cứu khẩn",
    ),
    (
        "Khu tập thể gỗ ngoài đê Phúc Tân có 5 hộ dân mất chỗ ở do ngập ngang cửa sổ, đề nghị lực lượng chức năng đón sang khu tạm cư an toàn đêm nay.",
        "help_shelter",
        3,
        "Nhiều hộ dân cần di dời sang điểm tạm cư",
    ),
    # ------------------------------------------------------------------
    # 2. deliver_supply (10 rows; priority = 3 if medical_help else 2)
    # ------------------------------------------------------------------
    (
        "Cần gấp nhân viên y tế và thuốc hạ sốt tại ngõ 45 Hàm Tử Quan, có em bé sốt cao 39,5 độ giữa vùng ngập không ra hiệu thuốc mua được.",
        "deliver_supply",
        3,
        "Y tế khẩn cấp — nâng ưu tiên lên 3",
    ),
    (
        "Một bác ở phố Phúc Tân bị trượt ngã rách chân chảy nhiều máu khi kê đồ chạy lũ, cần túi sơ cứu băng gạc và hỗ trợ y tế ngay.",
        "deliver_supply",
        3,
        "Người bị thương chảy máu — nâng ưu tiên lên 3",
    ),
    (
        "Nhà ông ngoại mình ở xóm bãi Phúc Xá bị tiểu đường đã hết thuốc tiêm insulin mà quanh nhà ngập ngang bụng, xin đội tình nguyện chuyển thuốc vào gấp.",
        "deliver_supply",
        3,
        "Cần tiếp tế thuốc thiết yếu — nâng ưu tiên lên 3",
    ),
    (
        "Xóm trọ cuối đường Bạch Đằng bị cắt điện nước sạch từ sáng qua, gần 20 người đang thiếu nước uống đóng chai, mong được tiếp tế vài thùng nước lọc.",
        "deliver_supply",
        2,
        "Thiếu nước uống sạch tại khu ngập",
    ),
    (
        "Điểm tạm trú tại nhà văn hóa gần cửa khẩu Chương Dương Độ hiện có khoảng 60 người dân mới sơ tán, đang thiếu cơm hộp, bánh mì và sữa cho trẻ em.",
        "deliver_supply",
        2,
        "Cần lương thực, thực phẩm tại điểm tránh trú",
    ),
    (
        "Khu vực ngõ 32 An Dương còn 8 hộ ở lại tầng 2 trông nhà nhưng hết sạch đồ ăn khô và nước uống, nhờ xuồng tiếp tế mang giúp mì tôm và lương khô.",
        "deliver_supply",
        2,
        "Tiếp tế thực phẩm khô cho hộ bám trụ tầng 2",
    ),
    (
        "Người dân bãi Tân Ấp lên đê tránh lũ vội nên bị ướt hết, trời đang mưa lạnh rất cần áo mưa, chăn mỏng và quần áo khô cho người già và trẻ nhỏ.",
        "deliver_supply",
        2,
        "Cần quần áo khô, chăn mỏng và áo mưa",
    ),
    (
        "Nhờ nhóm thiện nguyện hỗ trợ thêm nước sạch, đèn pin và nến cho các hộ dân bị cô lập ở đoạn cuối phố Bảo Linh, Phúc Tân tối nay.",
        "deliver_supply",
        2,
        "Cần nước sạch và nhu yếu phẩm cơ bản",
    ),
    (
        "Trạm y tế tạm khu vực Hồng Hà cần bổ sung gấp thuốc nhỏ mắt, cồn sát trùng, oresol và băng cá nhân để phát cho bà con vùng ngập nước sông Hồng.",
        "deliver_supply",
        2,
        "Bổ sung vật tư y tế cơ bản",
    ),
    (
        "Mấy gia đình có trẻ sơ sinh trú tạm ở hành lang trường tiểu học khu nội đê đang cần gấp tã bỉm, sữa công thức và nước ấm pha sữa.",
        "deliver_supply",
        2,
        "Cần sữa và đồ dùng thiết yếu cho trẻ sơ sinh",
    ),
    # ------------------------------------------------------------------
    # 3. close_road (10 rows, priority = 2)
    # ------------------------------------------------------------------
    (
        "Cửa khẩu Phúc Tân đoạn nối ra đường Trần Nhật Duật đã ngập sâu hơn nửa mét, nhiều xe máy chết máy hàng loạt, đề nghị rào chắn cấm phương tiện đi xuống.",
        "close_road",
        2,
        "Ngập sâu cửa khẩu Phúc Tân cần chốt chặn",
    ),
    (
        "Phố Hồng Hà đoạn gầm cầu Chương Dương nước dâng ngập hết bánh ô tô con, chảy xiết rất nguy hiểm, cần lực lượng đặt biển cảnh báo và phân luồng ngay.",
        "close_road",
        2,
        "Trục đường ven sông ngập sâu cần đóng đường",
    ),
    (
        "Một cây xà cừ lớn vừa bật gốc đổ chắn ngang lối vào đường An Dương, đè vào dây cáp viễn thông khiến xe cứu hộ không thể đi qua.",
        "close_road",
        2,
        "Cây đổ chắn ngang tuyến đường tiếp cận",
    ),
    (
        "Trạm biến áp ở đầu ngõ 210 Phúc Xá bị nước ngập sát bệ móng, phát ra tiếng nổ lách tách, đề nghị điện lực cắt điện khẩn cấp và phong tỏa khu vực.",
        "close_road",
        2,
        "Sự cố điện nguy hiểm cần phong tỏa",
    ),
    (
        "Tuyến đường xuống cửa khẩu Tân Ấp xuất hiện đoạn mặt đường bị sụt lún rộng khoảng 2 mét sát miệng cống thoát nước, không cho xe tải đi vào nữa.",
        "close_road",
        2,
        "Hư hỏng sụt lún hạ tầng đường bộ",
    ),
    (
        "Bức tường gạch cũ của khu kho ven phố Chương Dương Độ bị ngâm nước lâu đã nghiêng và nứt toác, có nguy cơ đổ sập ra lòng đường, cần giăng dây cấm qua lại.",
        "close_road",
        2,
        "Công trình nguy cơ sập ra mặt đường",
    ),
    (
        "Cầu Chương Dương tạm thời hạn chế xe khách, xe tải và toàn bộ xe máy lưu thông qua làn hỗn hợp do mực nước sông Hồng dâng cao và gió mạnh.",
        "close_road",
        2,
        "Hạn chế lưu thông cầu vượt sông",
    ),
    (
        "Đoạn đường Nghĩa Dũng giao với phố Phúc Xá nước tràn ngập lút nắp cống, có hố ga bị bật nắp rất khó thấy, cần rào barie chặn người đi đường.",
        "close_road",
        2,
        "Đường ngập bật nắp cống cần rào chắn",
    ),
    (
        "Đường dây điện hạ thế ở ngõ 88 Vọng Hà bị đứt sà xuống sát mặt nước ngập, tuyệt đối cấm người dân lội qua đoạn này chờ thợ điện xử lý.",
        "close_road",
        2,
        "Dây điện đứt sát mặt nước cần cô lập",
    ),
    (
        "Hầm chui và lối rẽ từ Trần Quang Khải ra Hàm Tử Quan đã đóng van chống tràn, xe cộ ùn tắc dài, mọi người chủ động chuyển hướng theo đường nội đê.",
        "close_road",
        2,
        "Đóng cửa khẩu chống tràn, phân luồng giao thông",
    ),
    # ------------------------------------------------------------------
    # 4. inform_alert (10 rows, priority = 1)
    # ------------------------------------------------------------------
    (
        "Cảnh báo khẩn: mực nước sông Hồng tại trạm thủy văn Hà Nội lúc 22h đã vượt mức Báo động II và tiếp tục lên nhanh khoảng 10 cm mỗi giờ.",
        "inform_alert",
        1,
        "Bản tin mực nước sông Hồng vượt BĐ II",
    ),
    (
        "Thông báo cho bà con vùng bãi Phúc Xá: nước đang tràn qua mép bờ kè phía bến đò, dự kiến 2 tiếng nữa sẽ vào các ngõ trũng thấp ngoài đê.",
        "inform_alert",
        1,
        "Cảnh báo nước bắt đầu tràn mép bãi",
    ),
    (
        "Theo dự báo khí tượng thủy văn, hoàn lưu sau bão còn gây mưa vừa đến mưa to tại thượng nguồn và khu vực Hà Nội trong đêm nay đến trưa mai.",
        "inform_alert",
        1,
        "Dự báo mưa lớn hoàn lưu sau bão",
    ),
    (
        "Mọi người ở Phúc Tân chú ý: hồ thủy điện phía thượng lưu vẫn đang xả lũ nên mực nước sông Hồng sáng mai có thể tiệm cận mức 11,3 mét gần Báo động III.",
        "inform_alert",
        1,
        "Thông tin xả lũ thượng lưu và đỉnh lũ dự báo",
    ),
    (
        "Cập nhật lúc 19h30: gió giật mạnh kèm mưa rào nặng hạt dọc khu vực cầu Long Biên, dòng nước sông Hồng chảy rất đục và xiết, bà con hạn chế ra bờ sông xem lũ.",
        "inform_alert",
        1,
        "Quan sát thời tiết xấu và dòng chảy xiết",
    ),
    (
        "UBND phường phát loa khuyến cáo các hộ dân sinh sống ở khu vực ngoài đê Chương Dương Độ chủ động kê cao tài sản, chuẩn bị giấy tờ tùy thân sẵn sàng di dời.",
        "inform_alert",
        1,
        "Cảnh báo sớm khuyến cáo kê đồ phòng lũ",
    ),
    (
        "Tin nhanh thời tiết: ra-đa vừa ghi nhận vùng mây đối lưu dày đặc đang di chuyển vào nội thành Hà Nội, nguy cơ xảy ra dông lốc và ngập úng cục bộ.",
        "inform_alert",
        1,
        "Cảnh báo dông lốc và mưa lớn từ ra-đa",
    ),
    (
        "Nước ở khu bãi giữa sông Hồng vừa dâng thêm gần 40 cm chỉ trong vòng 3 tiếng chiều nay, hoa màu ven bãi gần như đã chìm dưới mặt nước.",
        "inform_alert",
        1,
        "Cập nhật tốc độ dâng nước bãi giữa",
    ),
    (
        "Cảnh báo lũ lên chậm nhưng duy trì ở mức cao suốt 24 giờ tới trên hạ lưu sông Hồng, nguy cơ sạt lở bờ bãi tại các khu vực đất yếu ven sông.",
        "inform_alert",
        1,
        "Cảnh báo duy trì lũ cao và nguy cơ sạt lở",
    ),
    (
        "Đêm nay triều cường kết hợp mưa lớn làm khả năng tiêu thoát nước kém, các khu dân cư sát đê hữu Hồng cần theo dõi sát thông báo mới nhất trên nhóm Zalo tổ dân phố.",
        "inform_alert",
        1,
        "Khuyến cáo theo dõi diễn biến mực nước",
    ),
    # ------------------------------------------------------------------
    # 5. irrelevant (10 rows, priority = 0)
    # ------------------------------------------------------------------
    (
        "Trưa nay có ai biết quán bún chả hay phở bò nào gần phố cổ giao hàng nhanh không, ngồi làm việc ở nhà đói bụng quá.",
        "irrelevant",
        0,
        "Hỏi quán ăn đời thường",
    ),
    (
        "Tối nay đội tuyển Việt Nam đá giao hữu lúc mấy giờ thế mọi người, phát trên kênh nào để mình mở TV xem cùng gia đình?",
        "irrelevant",
        0,
        "Hỏi lịch xem bóng đá",
    ),
    (
        "Mình cần thanh lý gấp chiếc bàn học gỗ ép và ghế xoay văn phòng còn mới 90%, giá 650 nghìn, ai lấy tự qua chở nhé.",
        "irrelevant",
        0,
        "Tin rao vặt mua bán đồ cũ",
    ),
    (
        "Chúc mừng sinh nhật anh Minh trưởng phòng, chúc anh tuổi mới thật nhiều sức khỏe, bình an và hoàn thành xuất sắc mọi dự án!",
        "irrelevant",
        0,
        "Lời chúc mừng sinh nhật cá nhân",
    ),
    (
        "Có bạn nào giới thiệu giúp mình khóa học lập trình Python và phân tích dữ liệu online chất lượng cho người mới bắt đầu không ạ?",
        "irrelevant",
        0,
        "Hỏi khóa học lập trình",
    ),
    (
        "Hôm nay shop mình xả kho giày thể thao nam nữ đồng giá 299k, miễn phí vận chuyển toàn quốc cho đơn đặt từ 2 đôi trở lên.",
        "irrelevant",
        0,
        "Quảng cáo bán hàng online",
    ),
    (
        "Cảm ơn các bạn lớp 61PM2 đã gửi tài liệu ôn thi rất chi tiết, cuối tuần rảnh cả nhóm hẹn đi cà phê gần hồ Hoàn Kiếm nhé.",
        "irrelevant",
        0,
        "Trò chuyện sinh viên không liên quan lũ",
    ),
    (
        "Cho mình hỏi thủ tục gia hạn căn cước công dân và đổi giấy phép lái xe trực tuyến trên cổng dịch vụ công mất khoảng bao lâu?",
        "irrelevant",
        0,
        "Hỏi thủ tục hành chính thông thường",
    ),
    (
        "Bộ phim chiếu rạp cuối tuần này phần hình ảnh và âm thanh quá đỉnh, cốt truyện cảm động từ đầu đến cuối, rất đáng để ra rạp xem.",
        "irrelevant",
        0,
        "Nhận xét phim ảnh giải trí",
    ),
    (
        "Mèo anh lông ngắn nhà mình sáng nay vừa ngủ dậy đã đòi ăn pate, nằm cuộn tròn trên ghế sofa nhìn buồn cười không chịu nổi.",
        "irrelevant",
        0,
        "Bài đăng đời sống thú cưng",
    ),
]


def build_vn_zeroshot_dataset() -> pd.DataFrame:
    """Validate and save the 50-sentence Vietnamese zero-shot test CSV."""
    ensure_directories()

    assert len(VN_SAMPLES) == VN_ZEROSHOT_TOTAL, (
        f"Expected {VN_ZEROSHOT_TOTAL} rows, got {len(VN_SAMPLES)}"
    )

    counts = Counter(row[1] for row in VN_SAMPLES)
    for label in LABEL_NAMES:
        assert counts[label] == VN_ZEROSHOT_PER_CLASS, (
            f"Label '{label}' has {counts[label]} rows, expected {VN_ZEROSHOT_PER_CLASS}"
        )

    texts = [row[0].strip() for row in VN_SAMPLES]
    assert len(set(texts)) == VN_ZEROSHOT_TOTAL, "Duplicate sentences detected!"

    records = [
        {
            "id": idx,
            "text_raw": text_raw.strip(),
            "true_label": label,
            "true_priority": int(priority),
            "note": note.strip(),
        }
        for idx, (text_raw, label, priority, note) in enumerate(VN_SAMPLES, start=1)
    ]
    df = pd.DataFrame(records)
    df.to_csv(VN_ZEROSHOT_PATH, index=False, encoding="utf-8", lineterminator="\n")
    return df


def main() -> None:
    df = build_vn_zeroshot_dataset()
    print(f"Saved {len(df)} Vietnamese zero-shot samples -> {VN_ZEROSHOT_PATH}")
    print(df["true_label"].value_counts().reindex(LABEL_NAMES).to_string())


if __name__ == "__main__":
    main()
