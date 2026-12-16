"""Generate the balanced 50-sentence Vietnamese auxiliary evaluation set for Hue.

Context:
  Synthetic crowdsourced flood messages situated within the central downstream
  Perfume River study area in Hue City (Dong Ba Market, Chuong Duong, Gia Hoi,
  Con Hen - Phu Luu Bridge, Dap Da, Nguyen Cong Tru, Phu Hoi, Vy Da, Citadel).
  Includes 6 well-meaning non-actionable comments (post-boosting, prayers,
  empathy) plus 4 everyday unrelated posts inside the `irrelevant` class.

Governance (Plan V2.1, Section 5.1.2):
  - Strictly synthetic; NOT real Hue-S or SOS 75 operational logs.
  - Locked before model evaluation; completely separated from train, validation,
    hyperparameter tuning, and model selection.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from src.config import (
    LABEL_NAMES,
    VN_ZEROSHOT_MAX_WELL_MEANING_IRRELEVANT,
    VN_ZEROSHOT_MIN_WELL_MEANING_IRRELEVANT,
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
        "Cứu gấp! Nhà em ở kiệt 42 đường Ưng Bình trên Cồn Hến nước sông Hương tràn vào ngập ngang ngực, có bà nội 84 tuổi không tự đi được, cần xuồng cứu hộ vào đón ngay!",
        "help_shelter",
        3,
        "Người cao tuổi mắc kẹt tại Cồn Hến cần xuồng sơ tán",
    ),
    (
        "Gia đình 5 người có 2 trẻ nhỏ đang kẹt trên gác lửng nhà cấp 4 đoạn đường Chương Dương gần chợ Đông Ba, nước lên rất nhanh, xin lực lượng chức năng hỗ trợ di dời khẩn cấp.",
        "help_shelter",
        3,
        "Hộ gia đình có trẻ nhỏ kẹt trên gác lửng đường Chương Dương",
    ),
    (
        "Khu nhà trọ sinh viên cuối kiệt đường Nguyễn Công Trứ, khu vực Phú Hội (phường Thuận Hóa) đã ngập sâu hơn 1,2 mét, 8 bạn bị cô lập không có đường ra, nhờ đội SOS 75 cho thuyền vào đưa tới điểm trú ẩn.",
        "help_shelter",
        3,
        "Nhóm sinh viên bị cô lập tại khu vực Phú Hội (phường Thuận Hóa) cần xuồng sơ tán",
    ),
    (
        "Khẩn cấp bên Vỹ Dạ: hộ ông Hùng gần nhánh sông Như Ý đường Hàn Mặc Tử bị ngập lút tầng trệt, có người mới mổ chân không lội nước được, cần cáng và ca nô đưa ra nơi an toàn.",
        "help_shelter",
        3,
        "Người hạn chế vận động tại Vỹ Dạ cần hỗ trợ sơ tán",
    ),
    (
        "Chú Quang đi dọn quầy hàng ở mép sông chợ Đông Ba từ 7h sáng đến giờ mất liên lạc hơn 3 tiếng, điện thoại thuê bao, gia đình lo lắng nhờ đội cứu nạn tìm kiếm giúp ạ.",
        "help_shelter",
        3,
        "Tin báo mất liên lạc cần tìm kiếm cứu nạn khu vực Đông Ba",
    ),
    (
        "Ai biết điểm trường học hay trụ sở nào trên đường Lê Lợi hoặc Hùng Vương còn chỗ nhận dân tránh lũ không? Nhà em 6 người chạy từ Cồn Hến sang đang đứng trú tạm dưới hiên ướt lạnh quá.",
        "help_shelter",
        3,
        "Hộ dân sơ tán cần bố trí điểm trú ẩn còn chỗ",
    ),
    (
        "Kiệt 18 đường Bạch Đằng ven sông Đông Ba có cụ bà sống một mình bị nước tràn vào nhà ngập tới giường, cửa gỗ kẹt không mở nổi, mong phường Phú Xuân cử người tới hỗ trợ gấp.",
        "help_shelter",
        3,
        "Người già sống đơn thân mắc kẹt ven sông Đông Ba",
    ),
    (
        "Ba hộ dân thuê nhà sát bờ sông khu vực đường Chi Lăng gần cầu Gia Hội phải trèo lên mái tôn vẫy đèn pin cầu cứu vì nước chảy xiết quanh hẻm, cần xuồng máy tiếp cận ngay.",
        "help_shelter",
        3,
        "Nhiều hộ dân leo mái nhà cầu cứu gần cầu Gia Hội",
    ),
    (
        "Quán ăn nhỏ đầu đường Nguyễn Sinh Cung gần Đập Đá bị nước ngập ngang cửa sổ, còn 4 nhân viên mắc kẹt phía sau không thể tự lội ra đường lớn, xin cứu hộ hỗ trợ đưa sang khu cao ráo.",
        "help_shelter",
        3,
        "Người lao động mắc kẹt gần Đập Đá cần sơ tán",
    ),
    (
        "Khu tập thể cũ gần kiệt đường Phạm Ngũ Lão, Phú Hội bị nước dâng cắt lối ra từ sáng, có phụ nữ mang thai tháng cuối cần được đưa sớm sang nơi tạm trú an toàn trước khi trời tối.",
        "help_shelter",
        3,
        "Phụ nữ mang thai ở Phú Hội cần ưu tiên sơ tán",
    ),
    # ------------------------------------------------------------------
    # 2. deliver_supply (10 rows; priority = 3 if medical emergency else 2)
    # ------------------------------------------------------------------
    (
        "Cần gấp nhân viên y tế và thuốc hạ sốt tại kiệt 25 đường Nguyễn Công Trứ, Phú Hội, có bé 3 tuổi sốt cao 39,5 độ co giật nhẹ giữa vùng ngập sâu không ra bệnh viện được.",
        "deliver_supply",
        3,
        "Y tế khẩn cấp cho trẻ nhỏ — nâng ưu tiên lên 3",
    ),
    (
        "Một tiểu thương ở đường Chương Dương gần chợ Đông Ba bị trượt ngã rách chân chảy nhiều máu khi kê dọn hàng chạy lũ, cần túi sơ cứu băng gạc và hỗ trợ y tế ngay.",
        "deliver_supply",
        3,
        "Người bị thương chảy máu khi chạy lũ — nâng ưu tiên lên 3",
    ),
    (
        "Ông ngoại mình ở Cồn Hến bị bệnh tiểu đường và huyết áp cao đã hết thuốc tiêm insulin mà cầu Phú Lưu ngập không đi mua được, xin đội cứu trợ chuyển thuốc y tế qua gấp.",
        "deliver_supply",
        3,
        "Cần chuyển thuốc điều trị thiết yếu — nâng ưu tiên lên 3",
    ),
    (
        "Xóm trọ trên đường Chu Văn An, Phú Hội bị cúp điện và mất nước sạch từ sáng, gần 25 người đang cạn nước uống đóng chai, nhờ tình nguyện viên tiếp tế giúp vài thùng nước lọc.",
        "deliver_supply",
        2,
        "Thiếu nước uống sạch tại khu trọ Phú Hội",
    ),
    (
        "Điểm tránh trú tạm tại khu vực trường học đường Đinh Tiên Hoàng trong Kinh thành hiện có hơn 70 bà con từ vùng trũng sang, đang cần thêm cơm hộp nóng, bánh mì và sữa cho trẻ nhỏ.",
        "deliver_supply",
        2,
        "Cần lương thực thực phẩm tại điểm trú ẩn",
    ),
    (
        "Mấy hộ bám trụ tầng 2 dọc đường Bạch Đằng, Gia Hội đã hết đồ ăn khô và đèn pin, nhờ xuồng tiếp tế đi qua ghé phát giúp mì tôm, lương khô và nước suối ạ.",
        "deliver_supply",
        2,
        "Tiếp tế thực phẩm khô cho hộ bám trụ tại nhà",
    ),
    (
        "Bà con từ xóm thấp Vỹ Dạ sang trú tạm ở khu cao gần đường Bà Triệu chạy lũ vội nên ướt sũng hết, trời mưa lạnh rất cần quần áo khô, chăn mỏng và áo mưa cho người già.",
        "deliver_supply",
        2,
        "Cần quần áo khô, chăn mỏng và áo mưa",
    ),
    (
        "Kiệt sâu đường Mai Thúc Loan bị nước vây quanh từ trưa, khoảng 10 gia đình có em bé sơ sinh cần gấp tã bỉm, sữa công thức và bình nước ấm pha sữa.",
        "deliver_supply",
        2,
        "Cần sữa và nhu yếu phẩm cho trẻ sơ sinh",
    ),
    (
        "Điểm hỗ trợ cộng đồng gần cầu Đông Ba cần bổ sung thêm áo phao trẻ em, thuốc nhỏ mắt, cồn sát trùng và gói oresol để phát cho các hộ ở lại khu vực ngập.",
        "deliver_supply",
        2,
        "Bổ sung vật tư y tế cơ bản và áo phao",
    ),
    (
        "Cụm dân cư cuối đường Hàn Mặc Tử, Vỹ Dạ bị cô lập từ sáng sớm, hiện thiếu nước uống sạch, nến và thực phẩm ăn liền cho khoảng 15 người ở các căn gác cao.",
        "deliver_supply",
        2,
        "Tiếp tế nước sạch và đồ ăn liền tại Vỹ Dạ",
    ),
    # ------------------------------------------------------------------
    # 3. close_road (10 rows, priority = 2)
    # ------------------------------------------------------------------
    (
        "Đập Đá nối đường Lê Lợi sang Nguyễn Sinh Cung đã bị nước sông Hương tràn qua chảy xiết rất nguy hiểm, đề nghị lực lượng chức năng rào chắn cấm tuyệt đối xe máy và người đi bộ qua lại.",
        "close_road",
        2,
        "Đập Đá tràn nước chảy xiết cần chốt chặn đóng đường",
    ),
    (
        "Đường dẫn lên cầu Phú Lưu phía bờ Cồn Hến đã ngập sâu lút bánh xe, ô tô và xe máy không thể lưu thông, cần đặt biển cảnh báo đóng lối và hướng dẫn người dân không cố vượt.",
        "close_road",
        2,
        "Đường dẫn cầu Phú Lưu ngập sâu bị cắt lối",
    ),
    (
        "Đường Chương Dương khu vực sát chợ Đông Ba nước ngập 0,6 đến 0,7 mét khiến nhiều xe chết máy chắn ngang lòng đường, đề nghị chốt chặn đầu đường Trần Hưng Đạo để phân luồng.",
        "close_road",
        2,
        "Đường Chương Dương ngập sâu cần rào chắn phân luồng",
    ),
    (
        "Tuyến Nguyễn Công Trứ giao Võ Thị Sáu và Phạm Ngũ Lão nước dâng ngập quá nửa bánh ô tô con, có miệng cống bị bật nắp rất khó thấy, cần giăng dây cấm phương tiện đi vào.",
        "close_road",
        2,
        "Đường Nguyễn Công Trứ ngập sâu bật nắp cống",
    ),
    (
        "Một cây phượng lớn trên đường Trần Hưng Đạo đoạn gần cầu Trường Tiền vừa bật gốc đổ chắn hết hai làn đường, đè đứt dây cáp làm xe cứu hộ không qua được.",
        "close_road",
        2,
        "Cây xanh bật gốc chắn ngang tuyến trục Trần Hưng Đạo",
    ),
    (
        "Trạm biến áp ở đầu kiệt đường Chi Lăng gần sông Đông Ba bị nước ngập sát bệ móng, phát tia lửa và tiếng nổ lách tách, đề nghị điện lực cắt điện và phong tỏa ngay đoạn đường này.",
        "close_road",
        2,
        "Sự cố trạm biến áp nguy hiểm cần phong tỏa hạ tầng",
    ),
    (
        "Đoạn đường Bạch Đằng sát bờ kè sông Đông Ba xuất hiện vết sụt lún mặt đường rộng hơn 1 mét sát chân cầu, rất nguy hiểm cho xe tải cứu trợ đi qua, cần rào cảnh báo gấp.",
        "close_road",
        2,
        "Sụt lún mặt đường ven bờ kè sông Đông Ba",
    ),
    (
        "Bức tường rào cũ của dãy nhà kho gần đường Hùng Vương đoạn hướng về Phú Hội bị ngâm nước lâu đã nghiêng hẳn ra lòng đường, nguy cơ đổ sập, đề nghị cấm qua lại.",
        "close_road",
        2,
        "Công trình nứt nghiêng có nguy cơ đổ ra đường",
    ),
    (
        "Dây điện hạ thế trên đường Phạm Văn Đồng đoạn qua Vỹ Dạ bị gió quật đứt sà sát mặt nước ngập, tuyệt đối không cho xe cộ và người dân lội qua chờ điện lực khắc phục.",
        "close_road",
        2,
        "Dây điện đứt sà sát mặt nước cần cô lập tuyến đường",
    ),
    (
        "Hai đầu lối xuống công viên bờ sông dưới chân cầu Phú Xuân đã ngập sâu và trơn trượt, lực lượng cần dựng barie chặn xe đi tắt xuống đường ven sông.",
        "close_road",
        2,
        "Chốt chặn lối ven sông dưới chân cầu Phú Xuân",
    ),
    # ------------------------------------------------------------------
    # 4. inform_alert (10 rows, priority = 1)
    # ------------------------------------------------------------------
    (
        "Cảnh báo khẩn: mực nước sông Hương tại trạm thủy văn Kim Long lúc 8h sáng nay đã lên 3,75 mét, vượt Báo động III và vẫn đang tiếp tục dâng nhanh.",
        "inform_alert",
        1,
        "Cập nhật mực nước Kim Long vượt Báo động III",
    ),
    (
        "Bản tin lúc 11h: nước sông Hương tại Kim Long đạt 4,30 mét, dự báo chiều tối nay còn có thể lên gần 5 mét, bà con vùng trũng Đông Ba và Phú Hội chủ động kê cao tài sản.",
        "inform_alert",
        1,
        "Dự báo mực nước tiếp tục tăng chiều tối",
    ),
    (
        "Thông báo trên ứng dụng Hue-S: mưa lớn kéo dài tại thượng nguồn sông Hương và nội thành Huế trong nhiều giờ tới, nguy cơ ngập sâu diện rộng ở hạ lưu.",
        "inform_alert",
        1,
        "Cảnh báo mưa lớn và ngập hạ lưu trên Hue-S",
    ),
    (
        "Ban quản lý chợ Đông Ba phát loa thông báo tiểu thương dọc đường Chương Dương khẩn trương di dời hàng hóa lên khu vực cao bên Trần Hưng Đạo và cầu Gia Hội trước khi nước lên tiếp.",
        "inform_alert",
        1,
        "Thông báo cảnh báo di dời hàng hóa tại chợ Đông Ba",
    ),
    (
        "Quan sát thực tế quanh khu vực Đập Đá – Nguyễn Công Trứ: từ 7h đến 10h sáng mực nước đã tăng thêm gần 60 cm, dòng chảy qua sông Như Ý đang dâng rất nhanh.",
        "inform_alert",
        1,
        "Cập nhật tốc độ dâng nước tại Đập Đá và sông Như Ý",
    ),
    (
        "Cảnh báo cho bà con phường Vỹ Dạ: nước sông Hương đã bắt đầu tràn lên vỉa hè một số tuyến đường gần sông, ai gửi ô tô ở bãi thấp nên sớm kiểm tra chuyển lên chỗ cao.",
        "inform_alert",
        1,
        "Cảnh báo nước bắt đầu tràn đường tại Vỹ Dạ",
    ),
    (
        "Bà con ở Cồn Hến lưu ý: nước quanh cồn đang lên rất nhanh kèm mưa nặng hạt, nên tranh thủ kê đồ điện tử và sắp xếp giấy tờ tùy thân sẵn sàng di chuyển trước khi cầu Phú Lưu ngập.",
        "inform_alert",
        1,
        "Cảnh báo sớm cho cư dân Cồn Hến",
    ),
    (
        "Tin thời tiết nhanh tại TP Huế: vùng mây đối lưu dày tiếp tục gây mưa to đến rất to suốt chiều nay, mực nước sông Đông Ba dâng cao làm tiêu thoát nước đô thị rất chậm.",
        "inform_alert",
        1,
        "Cập nhật mưa lớn và tình trạng thoát nước đô thị",
    ),
    (
        "Đài Khí tượng Thủy văn dự báo lũ trên sông Hương duy trì ở mức trên Báo động III trong 12 đến 24 giờ tới, đề phòng ngập kéo dài ở các khu dân cư thấp trũng trung tâm.",
        "inform_alert",
        1,
        "Dự báo duy trì lũ cao trên Báo động III",
    ),
    (
        "Thông báo mới từ địa phương: nước sông Hương lúc chiều tối có xu hướng lên chậm lại quanh đỉnh nhưng vẫn ở mức rất cao, bà con hạn chế ra bờ sông xem lũ để bảo đảm an toàn.",
        "inform_alert",
        1,
        "Cập nhật diễn biến quanh đỉnh lũ và khuyến cáo an toàn",
    ),
    # ------------------------------------------------------------------
    # 5. irrelevant (10 rows, priority = 0)
    #    Includes 6 well-meaning non-actionable comments (boosting/prayers/empathy)
    #    and 4 everyday unrelated posts (Plan V2.1 Section 5.1.2).
    # ------------------------------------------------------------------
    (
        "Chấm đẩy bài lên đầu cho các đội cứu hộ ở Huế thấy sớm ạ, mọi người vào tương tác để tin không bị trôi nhé!",
        "irrelevant",
        0,
        "Bình luận thiện chí: đẩy bài không chứa sự cố cụ thể",
    ),
    (
        "Cầu mong trời mau ngớt mưa, cầu bình an cho toàn thể bà con TP Huế và các anh em cứu hộ tối nay ạ.",
        "irrelevant",
        0,
        "Bình luận thiện chí: cầu bình an cho người dân Huế",
    ),
    (
        "Thương bà con Cồn Hến với tiểu thương chợ Đông Ba quá, năm nào mùa mưa lũ cũng cực khổ, cố lên Huế ơi!",
        "irrelevant",
        0,
        "Bình luận thiện chí: bày tỏ cảm thông và động viên",
    ),
    (
        "Up phụ bài để mọi người chia sẻ rộng rãi giúp đỡ bà con khu vực Phú Hội (phường Thuận Hóa) và phường Vỹ Dạ sớm vượt qua đợt mưa lũ này nhé.",
        "irrelevant",
        0,
        "Bình luận thiện chí: up phụ chia sẻ bài viết",
    ),
    (
        "Cảm ơn đội SOS 75 và các chiến sĩ không quản mưa gió vất vả từ sáng tới giờ, chúc mọi người luôn mạnh khỏe và bình an.",
        "irrelevant",
        0,
        "Bình luận thiện chí: gửi lời cảm ơn lực lượng hỗ trợ",
    ),
    (
        "Mình đang đi làm xa không về phụ gia đình được, chỉ biết thả tim cầu chúc nước sông Hương mau rút để Huế sớm yên bình trở lại.",
        "irrelevant",
        0,
        "Bình luận thiện chí: chia sẻ cảm xúc và cầu mong nước rút",
    ),
    (
        "Cuối tuần này có ai gợi ý quán bún bò Huế với quán cà phê muối nào ngon quanh khu vực đường Lê Lợi không, bạn mình ở Đà Nẵng sắp ra chơi.",
        "irrelevant",
        0,
        "Đời thường: hỏi quán ăn uống và cà phê tại Huế",
    ),
    (
        "Tối nay đội tuyển Việt Nam đá giao hữu lúc mấy giờ thế mọi người, phát sóng trên kênh nào để mình mở TV xem cùng nhà?",
        "irrelevant",
        0,
        "Đời thường: hỏi lịch phát sóng bóng đá",
    ),
    (
        "Mình cần thanh lý bộ bàn học gỗ và ghế xoay văn phòng còn mới 90% ở khu vực Hùng Vương, giá 600 nghìn, ai lấy tự qua chở giúp nhé.",
        "irrelevant",
        0,
        "Đời thường: tin rao vặt mua bán đồ cũ",
    ),
    (
        "Có bạn nào giới thiệu giúp mình khóa học lập trình Python và phân tích dữ liệu GIS cơ bản cho sinh viên năm cuối không ạ?",
        "irrelevant",
        0,
        "Đời thường: hỏi tài liệu và khóa học lập trình",
    ),
]


def build_vn_zeroshot_dataset() -> pd.DataFrame:
    """Validate and save the 50-sentence Hue Vietnamese auxiliary test CSV."""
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

    well_meaning_count = sum(
        1
        for _, label, _, note in VN_SAMPLES
        if label == "irrelevant" and note.startswith("Bình luận thiện chí:")
    )
    assert (
        VN_ZEROSHOT_MIN_WELL_MEANING_IRRELEVANT
        <= well_meaning_count
        <= VN_ZEROSHOT_MAX_WELL_MEANING_IRRELEVANT
    ), (
        f"Expected {VN_ZEROSHOT_MIN_WELL_MEANING_IRRELEVANT}-"
        f"{VN_ZEROSHOT_MAX_WELL_MEANING_IRRELEVANT} well-meaning comments in irrelevant, "
        f"got {well_meaning_count}"
    )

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
    print(f"Saved {len(df)} Hue Vietnamese auxiliary test samples -> {VN_ZEROSHOT_PATH}")
    print(df["true_label"].value_counts().reindex(LABEL_NAMES).to_string())


if __name__ == "__main__":
    main()
