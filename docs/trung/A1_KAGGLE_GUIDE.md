# A1 trên Kaggle GPU — hướng dẫn cho Trung

## Trước khi bắt đầu

Thư mục input riêng tư được chuẩn bị ngoài repository; chọn thư mục đó khi upload. Branch bàn giao `trung-a1-ablation` giữ nguyên base thực nghiệm `bc1b31d100baf0f55a49154ee785c18489f3685f`.

`TEAM_CONFIRMED` dựa trên thông tin bạn chuyển tiếp trong yêu cầu, không có bản gốc tin nhắn trưởng nhóm hoặc hash training. Không ghi là HASH_VERIFIED. Notebook bằng chứng đã chạy trên Kaggle; bản làm sạch để bàn giao chưa được chạy lại sau khi đồng bộ cell.

Notebook bàn giao đã đồng bộ cách xử lý ZIP mà Kaggle có thể tự giải nén: nếu ZIP còn nguyên, kiểm SHA-256 của ZIP; nếu Kaggle chỉ mount thư mục đã giải nén, kiểm chính xác danh sách và SHA-256 từng file nguồn đã ghim. Trường hợp sau không thể kiểm trực tiếp hash byte của ZIP gốc. Bản notebook đã chạy và output được giữ riêng cùng kết quả nghiệm thu, không chép output vào notebook trong repository.

## Chuẩn bị source bundle đã ghim

Ưu tiên nhận **toàn bộ thư mục input A1 gốc qua kênh riêng tư được nhóm cho phép**, gồm hai checkpoint, `checkpoint_inventory.json`, `team_confirmation.json`, `upload_manifest.json`, `local_smoke/` và `a1_source_bundle.zip`. Notebook kiểm hash của manifest và từng file nên không tự sửa, tạo lại hoặc thay bằng bản khác. Không đưa checkpoint, predictions hay evidence vào Git. Bộ nguồn gồm đúng hai file:

| File | SHA-256 lịch sử |
|---|---|
| `src/evaluation/ablation_a1.py` | `86012cead647bce6760fc285c750789ac28a5a7db228ad5bdb1497caedd657e0` |
| `tests/test_ablation_a1.py` | `f2d27fc26107333adb376d8c2b330ab40fc001fd9d34a06359d8d33091904750` |

ZIP nguồn gốc được ghim SHA-256 `2bd70a435e64215b1056e109eaadad5b59c77f9c16e78458ef635739f35ee4a1`. Cần đúng cả byte ZIP để kiểm ZIP: một ZIP mới có cùng file nhưng metadata/nén khác có thể cho hash khác. Nếu chỉ có thư mục do Kaggle giải nén, notebook kiểm từng file đã ghim thay vì khẳng định kiểm được ZIP. Nếu thiếu input/manifest gốc, khôi phục từ bản tin cậy của nhóm; việc thay pin hoặc tái lập evidence phải được review và ghi nhận riêng, không thay hash lịch sử. Script A1 yêu cầu HEAD đúng `bc1b31d...`; notebook clone base đó rồi overlay bundle, thay vì chạy trực tiếp trên HEAD sau commit.

Trên Windows, `core.autocrlf=true` có thể chuyển LF thành CRLF khi checkout và làm hash byte của hai file nguồn thay đổi. Không dùng file đã đổi line ending để dựng bundle: lấy lại ZIP lịch sử tin cậy hoặc đọc blob Git nguyên byte và xác minh đúng các hash ở bảng trước khi đóng gói. Không sửa cấu hình Git toàn cục.

## Tạo input riêng tư và notebook

1. Tạo **Kaggle Dataset mới, Private**; upload toàn bộ nội dung thư mục `en-vi-a1-kaggle-upload\dataset` với cấu trúc thư mục được giữ nguyên. Đề xuất slug `trungdz12364/en-vi-a1-checkpoints`; không dùng dataset epoch 9. Không cần token hoặc Kaggle Secrets. Tự xác nhận trạng thái Private trước khi tạo.
2. Tạo notebook Kaggle riêng, import `notebooks/a1_ablation_kaggle.ipynb` từ checkout bàn giao, sau đó **Add Input** dataset vừa tạo. Kiểm tra **Sharing** của notebook riêng: quyền riêng tư của notebook và dataset được quản lý độc lập. Nếu slug/mount khác, notebook dò manifest và dừng nếu có nhiều bản trùng; có thể sửa `INPUT_HINT` khi cần.
3. Trong Settings bật GPU và **Internet**. Internet bắt buộc để clone repository GitHub đúng SHA; dependency thiếu/sai version cũng cần Internet. Dùng GPU 0 nếu hệ thống có nhiều GPU. Notebook không cài lại torch.
4. Chạy tuần tự các cell preflight, regression và smoke. Chỉ tiếp tục nếu `KAGGLE_A1_READY = YES`; benchmark được đo thực tế trên GPU Kaggle, không dùng thời gian RTX 4050.
5. Sau khi kiểm tra, sửa `CONFIRM_FULL_RUN = True` trong cell cấu hình và chạy lại từ đầu; sau đó chạy bốn stage theo thứ tự. Stage thực thi tuần tự, 1268 câu/stage, không train. Mỗi stage in thông báo đang chạy theo thời gian, không giả định phần trăm tiến độ.
6. Sau mỗi stage, dùng link snapshot nếu hiển thị hoặc khung Files/Output của Kaggle để **tải ZIP từ `/kaggle/working/` về Desktop**; giữ `A1_snapshot_01.zip`, `A1_snapshot_02.zip`, `A1_snapshot_03.zip`, rồi `A1_full_results.zip`. Đây là thao tác thủ công; `/kaggle/working` không phải bản sao bền vững và không thay thế tải xuống. So sánh SHA-256 in trên notebook với `Get-FileHash -Algorithm SHA256 'C:\duong-dan\snapshot.zip'` trên Windows trước khi tắt session.
7. Sau khi đủ bốn stage chạy cell tổng hợp, figures và export cuối; tải lại `A1_full_results.zip` sau khi figures được thêm và kiểm tra hash. `A1_snapshot_04_pre_figures.zip` giữ bản kết quả trước khi vẽ nếu cell export đổi tên bản đầu.

## Resume

Nếu session mất, upload snapshot đã tải thành Private Dataset riêng, Add Input, rồi đặt `RESUME_SNAPSHOT` đến file ZIP thực tế. Notebook kiểm CRC, SHA, 1268 dòng và marker từng stage trước restore. Sau khi restore, chỉ chạy các stage chưa có trong danh sách đã phục hồi; không chạy lại cell stage cũ vì snapshot cũ được bảo vệ khỏi ghi đè. Để không trộn benchmark, notebook còn yêu cầu **cùng GPU UUID**, driver, Python/PyTorch/CUDA, checkpoint path/hash, dataset/tokenizer, source, provenance và decoding config. GPU UUID hoặc mount path có thể đổi giữa các session Kaggle: khi khác, notebook từ chối ghép timing; giữ snapshot để tham khảo và chạy lại bốn stage trong session GPU mới. Không dùng Quick Save như backup duy nhất.

## Output và giới hạn

Full output là `a1-results/full`: manifest, prediction, evaluation, inference stats, BLEU theo nhóm, summary, ví dụ và figures PNG 300 DPI/PDF. Không so BLEU smoke với kết quả chính thức; không giả định beam tốt hơn greedy. Thời gian dự kiến chỉ là ngoại suy từ 10 câu smoke trên Kaggle. Không có kết quả thực nghiệm A1 full được tạo trong lúc chuẩn bị notebook.
