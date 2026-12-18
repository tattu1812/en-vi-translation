"""Write provisional, evidence-based EnViT5 annotations for the fixed T7 sample."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "results/analysis/t7/t7_three_model_predictions.csv"
OUT = ROOT / "results/analysis/t7/archive/envit5_t7_error_annotations.csv"

# Labels are provisional AI-assisted assessments. Evidence names the source span
# and the corresponding EnViT5 rendering; reference disagreement alone is not an error.
NOTES = {
82: ("no_clear_error", "Hy vọng mới, lòng tốt của người lạ và hỗ trợ quốc tế được giữ; cách diễn đạt tương đương source.", "high", "no", ""),
88: ("no_clear_error", "“ngày càng nhiều ... thành công trên toàn thế giới” giữ ý; “sân khấu TED” tương đương reference.", "high", "no", ""),
111: ("no_clear_error", "“gặp chứng tự kỷ” truyền đạt “encountered autism”; mệnh đề lặp phủ định vẫn giữ đối lập của source.", "medium", "no", ""),
115: ("no_clear_error", "“chẳng có chút hứng thú gì với tôi cả” giữ cường độ phủ định; không buộc phải thêm “hay điều gì khác” như reference.", "medium", "no", ""),
177: ("no_clear_error", "“Cảm ơn” là tương đương tự nhiên của “Thank you”.", "high", "no", ""),
196: ("no_clear_error", "“ở khắp mọi nơi” giữ nghĩa “everywhere”; reference diễn đạt cụ thể hơn nhưng không làm prediction sai.", "high", "no", ""),
219: ("mistranslation;lexical_choice", "Trong lời dẫn Conor nói cần “isolate you”; prediction dùng “tôi cô độc”, nghĩa là tôi ở một mình chứ không phải cô lập người kia. Đại từ “anh” trong lời thoại không được kết luận là sai nếu chưa rõ người nghe/ngữ cảnh.", "medium", "yes", "Cần ngữ cảnh nhân vật/người được xưng hô để đánh giá đại từ; nhận xét chỉ giới hạn ở lựa chọn “cô độc” cho isolate."),
228: ("no_clear_error", "“những khẩu súng đó” và nguyên nhân tổn thương lúc còn nhỏ được giữ; “ông ấy” là lựa chọn đại từ khả dĩ.", "medium", "no", ""),
249: ("omission;mistranslation", "“đổ cà phê vào đầu” bỏ “grinds”; “người vợ bị thương” không giữ nghĩa battered wife là người vợ bị bạo hành.", "high", "no", ""),
267: ("omission", "Source “I remarried” nói người nói kết hôn lại; prediction “Tôi kết hôn” lược nghĩa “lại” trong tiền tố “re-”, dù người đàn ông và ba đứa trẻ vẫn được giữ.", "high", "no", ""),
293: ("mistranslation;named_entities_numbers;omission;fluency", "“đảo Becker” sai Beagle; “chim ăn thịt gà” sai turkey vulture; bỏ sắc đỏ ở “scarlet heads”; “thỏa mãn sự thối rữa” diễn đạt gượng nghĩa revel in putridity.", "high", "no", ""),
298: ("no_clear_error", "“thách thức điều đó” và câu hỏi “Bạn có biết tại sao không?” truyền đạt đủ hai mệnh đề.", "high", "no", ""),
299: ("no_clear_error", "Source “MPs do not keep the environment clean” và prediction “MPs không làm cho môi trường sạch sẽ” đều giữ nguyên chủ thể viết tắt; chưa đủ ngữ cảnh để xác định MPs là ai hay cách mở rộng phù hợp.", "low", "yes", "Cần ngữ cảnh diễn giả/chủ đề để xác định MPs; không kết luận lỗi chỉ vì giữ nguyên chữ viết tắt."),
358: ("no_clear_error", "Source song song “education was prized and daughters were treasured”; prediction “giáo dục được trân trọng và các con gái được trân trọng” giữ cả hai vế. Lặp động từ phản ánh cấu trúc song song, chưa phải lỗi fluency rõ.", "medium", "no", ""),
363: ("no_clear_error", "Nghỉ hưu rồi biến nhà thành trường cho bé gái và phụ nữ trong khu phố được giữ đầy đủ.", "high", "no", ""),
393: ("no_clear_error", "Afghanistan “khác biệt so với ở Mỹ” tương đương ý source.", "high", "no", ""),
394: ("no_clear_error", "“sự mỏng manh của sự thay đổi” giữ fragility in changes; reference cũng dùng ý yếu ớt/dễ vỡ.", "medium", "yes", "“changes” không rõ là các thay đổi cụ thể hay quá trình thay đổi."),
408: ("mistranslation", "“phản đối sự thay đổi” đảo nghĩa protested for change; “hàng trăm ngàn” đúng source dù reference ghi “hàng ngàn”.", "high", "no", ""),
432: ("named_entities_numbers", "Tên riêng Stasi bị đổi thành “Statha”; số 2.0 được giữ.", "high", "no", ""),
470: ("no_clear_error", "“các trung tâm” có thể diễn đạt hubs; phần sau giải thích đó là những người lãnh đạo trong nhóm.", "medium", "yes", "Cần ngữ cảnh để xác định hubs là nút kết nối hay người dẫn dắt."),
493: ("no_clear_error", "Buổi diễn thuyết, ảnh ôm con vào sinh nhật đầu tiên và góc đường 57th/5th được giữ; “5th” là dạng viết số thứ tự chấp nhận được.", "medium", "no", ""),
524: ("repetition;word_order_grammar", "“từ phía tây đến phía tây” lặp west; chuỗi hướng đông–tây–nam bị hỏng.", "high", "no", ""),
525: ("no_clear_error", "Thời gian sáu tháng, gần 50.000 người chết, giải phóng đất nước và lật đổ bạo chúa được giữ; “kẻ độc tài” gần nghĩa tyrant.", "medium", "no", ""),
530: ("lexical_choice;fluency", "“niềm đam mê độc đáo”, “xây dựng khả năng” và “phát triển ... về kỹ năng” là các kết hợp gượng cho unique enthusiasm/capacity building/human development.", "high", "no", ""),
580: ("no_clear_error", "“Vậy thì sao?” là cách dịch phù hợp cho câu hỏi tu từ “so what?”.", "high", "no", ""),
587: ("no_clear_error", "“đơn giản nhất có thể, nhưng không thể đơn giản hơn” giữ ý giới hạn của “but no simpler”.", "high", "no", ""),
591: ("mistranslation", "“điểm mấu chốt” không phải nghĩa của bullet points trong ngữ cảnh dấu đầu dòng.", "high", "no", ""),
607: ("mistranslation;lexical_choice", "“khá đặc biệt” không chuyển tải privileged là có lợi thế/đặc ân; source nói người nói may mắn có thể đổi ấn tượng trong 10 giây.", "medium", "no", ""),
622: ("no_clear_error", "Người phụ nữ da trắng xinh đẹp và cách ngành gọi là cô gái quyến rũ được giữ; “ngành công nghiệp của tôi” khái quát nhưng không sai nghĩa rõ.", "medium", "no", ""),
682: ("lexical_choice", "“không đụng phải hàng xóm” gợi va chạm thể chất; bump into ở đây là tình cờ gặp, liên hệ với việc không chia sẻ tri thức.", "high", "no", ""),
685: ("no_clear_error", "Cho mượn/mượn đồ mà không gõ cửa vào lúc bất tiện được chuyển tải đầy đủ.", "high", "no", ""),
709: ("mistranslation;lexical_choice", "“khóc lớn” làm tear up thành khóc thành tiếng; “che chở” đổi consoled (an ủi) thành bảo vệ.", "high", "no", ""),
749: ("lexical_choice", "“chuyên sâu” không chính xác bằng expert clinical; “không gây tổn thương” gần ý non-invasive. Cụm “Chúng ta sẽ nói” có thể là nhận dạng sai “Well”.", "medium", "yes", "Source có thể chứa lỗi transcript “We'll/Well”; reference cũng dịch sai non-invasive nên không dùng reference làm chuẩn cho lỗi này."),
829: ("mistranslation;fluency", "Source cũng lặp “manufactured” có chủ đích (“reality that was manufactured”); không gán repetition cho việc lặp này. Prediction “thực tế sản xuất này được sản xuất” chọn nghĩa sản xuất hàng hóa thay cho thực tại được tạo dựng và tạo kết hợp từ khó hiểu.", "high", "no", ""),
863: ("no_clear_error", "“thay đổi cấu trúc của đất” tương đương thay đổi thành phần đất trong ngữ cảnh; quan hệ điều kiện được giữ.", "medium", "no", ""),
865: ("omission", "Source “a whole block of gardens ... in the same block” nêu cả một phạm vi/khu block gồm các vườn; prediction gọi đó là “cả một khu vườn” rồi lặp “trong cùng một khu vườn”, làm mất nghĩa phạm vi block. Không dựa riêng vào reference vì reference cũng lược same block.", "medium", "yes", "Cần ngữ cảnh diễn giả dùng block theo nghĩa ô phố hay một khu vực vườn."),
875: ("mistranslation", "“gangsta” thành “cuộc hỗn loạn” và shovel thành “cây gậy”; cả cụm khích lệ làm vườn bị đổi nghĩa.", "high", "yes", "Cách dùng tiếng lóng “get gangsta” cần thêm ngữ cảnh bài nói."),
891: ("no_clear_error", "Một trong sáu con sư tử bị giết ở Nairobi được giữ đúng.", "high", "no", ""),
927: ("lexical_choice", "“cách đặt đèn” chưa tự nhiên cho how to put/install them; các hộ thiếu đèn và việc lắp đặt vẫn được nêu.", "medium", "no", ""),
928: ("addition;lexical_choice", "Source “savanna grassland” không nói ven sông, nhưng prediction thêm “ven sông”; “nuôi bò của cha tôi” vẫn giữ thông tin bò thuộc về cha, nên không gán omission. “Nuôi” kém cụ thể hơn herding/chăn dắt.", "high", "no", ""),
929: ("no_clear_error", "“Và tôi đang ở đây ngày hôm nay” tương đương source.", "high", "no", ""),
935: ("no_clear_error", "Trong cùng prediction “Vậy là bạn nhận được học bổng này. Đúng vậy.”, “học bổng” dịch trực tiếp “this scholarship”, còn “Đúng vậy” đáp “Yep”; không phải nội dung từ câu trước.", "medium", "yes", "Đại từ “bạn”/“cháu” tùy quan hệ người hỏi và người nghe."),
1046: ("no_clear_error", "Mệnh đề điều kiện và ý họ sẽ không đến nói chuyện nếu không thì được giữ.", "high", "no", ""),
1057: ("no_clear_error", "Câu đang nhắc đến từ “I” và “we”; giữ nguyên we trong dấu trích dẫn là hợp lý, không phải bỏ sót dịch.", "medium", "yes", "Cần ngữ cảnh để xác định cách trình bày tên từ được đếm; source/reference đều là mảnh câu."),
1071: ("fluency", "Ngày 11 tháng 3 năm 2011 đúng theo source dù reference ghi tháng 11; “như phần còn lại của thế giới” thiếu động từ so sánh “đã làm” nên cấu trúc gượng.", "high", "no", ""),
1081: ("fluency;lexical_choice", "“bị bẩn thỉu” và “yêu nó” bám chữ nhưng không tự nhiên cho “got dirty, and we loved it” (lấm bẩn nhưng rất thích).", "medium", "yes", "Ngữ cảnh hoạt động khiến người nói bị bẩn chưa có trong mẫu."),
1099: ("mistranslation;word_order_grammar", "“có thêm những người sửa chữa cần được giúp đỡ” đảo quan hệ: source nói cần thêm retouchers, không phải retouchers cần được giúp.", "high", "no", ""),
1116: ("word_order_grammar;fluency;omission", "Source “The lady who brought us these photos” thành “Người phụ nữ mang chúng tôi những bức ảnh” (thiếu quan hệ mang ảnh đến cho chúng tôi); source qualification “as far as the photos go” bị lược trong “rất may mắn”. Cần ngữ cảnh ảnh để hiểu chính xác điều kiện may mắn.", "high", "yes", "Cụm “as far as the photos go” phụ thuộc tình trạng/khả năng phục hồi các bức ảnh."),
1135: ("fluency", "“Đó là tất cả những gì dự án này làm, về việc...” là cấu trúc gượng/lặp ý so với “That's all this project was about”.", "medium", "no", ""),
1259: ("lexical_choice", "Source “shine a light on slavery” dùng ẩn dụ nghĩa là đưa vấn đề chế độ nô lệ ra ánh sáng/thu hút chú ý. Prediction “chiếu sáng cho nạn nô lệ” giữ ẩn dụ nhưng kết hợp “chiếu sáng cho” gượng và dễ hiểu theo nghĩa chiếu sáng vật lý; đây là lựa chọn diễn đạt, không phải đổi chủ đề.", "medium", "no", ""),
}


def main() -> None:
    if OUT.exists():
        print(f"Existing annotation file preserved; refusing to regenerate or overwrite: {OUT}")
        return
    with SAMPLE.open(encoding="utf-8-sig", newline="") as stream:
        sample = list(csv.DictReader(stream))
    if len(sample) != 50 or {int(row["test_index"]) for row in sample} != set(NOTES):
        raise ValueError("Annotation indices must exactly match the fixed T7 50-sentence sample")
    fields = ["test_index", "envit5_prediction", "envit5_prediction_sha256", "envit5_error_types", "envit5_evidence", "envit5_confidence", "envit5_needs_context_review", "envit5_review_reason", "annotation_provenance", "annotation_status"]
    with OUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in sample:
            index = int(row["test_index"])
            labels, evidence, confidence, review, reason = NOTES[index]
            prediction = row["envit5_prediction"]
            writer.writerow({"test_index": index, "envit5_prediction": prediction, "envit5_prediction_sha256": hashlib.sha256(prediction.encode("utf-8")).hexdigest(), "envit5_error_types": labels, "envit5_evidence": evidence, "envit5_confidence": confidence, "envit5_needs_context_review": review, "envit5_review_reason": reason, "annotation_provenance": "AI_assisted_provisional;not_human_verified", "annotation_status": "provisional"})
    print(f"Wrote {len(sample)} provisional EnViT5 annotations to {OUT}")


if __name__ == "__main__":
    main()
