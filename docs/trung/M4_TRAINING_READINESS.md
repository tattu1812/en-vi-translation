# M4 Phase 1 — Training Readiness

Ngày 03/12/2026. Phạm vi: đồng bộ fast-forward và validation giới hạn trên CPU; không full training, không commit/push, không sửa code framework, proposal hay dữ liệu. **M4_TRAINING_READY=NO; M4_FULL_TRAINING_COMPLETE=NO.**

## 1. Git synchronization

Trước: `trungnguyen` HEAD `c516601b0c76bcc97e2c4229672c7494c019393c`; `git fetch origin`, xác minh HEAD là ancestor `origin/main`, sau đó `git merge --ff-only origin/main`. Sau: HEAD `affb13733d0344350e0e783e878893f91a3632f7`, bằng `origin/main`, local ahead `origin/trungnguyen` 5 commit. Không push. `TRUNG_TASK_AUDIT.md` vẫn untracked, SHA-256 `CCD85EAC3EBCC3E4EEB2FADFD7D464E0B564E544DE3DEEC41A585F086080DD5B`, `.venv` giữ nguyên. Kết quả thử được lưu trong `local_artifacts/` đã Git ignore, hai tên run riêng và kiểm tra không tồn tại trước khi chạy.

## 2. Shared training framework validation

`src/train.py` có `SPECS['lstm']`: trực tiếp gọi `Seq2SeqLSTM(dropout=...)` và `forward(src_ids, src_lengths, src_padding_mask, tgt_input_ids)`, Adam lr 0.001, betas (0.9,0.999), clip 1.0, scheduler LR hằng. `loss_terms` tính tổng NLL và label smoothing theo non-PAD, mặc định smoothing 0.1; validation dùng NLL không smoothing và cộng theo token. `train_epoch` autocast FP16 khi CUDA, GradScaler, backward, unscale trước clipping, optimizer/scheduler step. Default epochs=30, patience=5, batch=64, seed=42, dropout=0.3; `best.pt` theo validation loss, `last.pt` mỗi epoch; ghi `metrics.csv`, `run_info.json`. Early stopping theo số epoch không cải thiện có code, nhưng **chưa kiểm thử thực tế** kích hoạt tại patience 5. LSTM CPU dry-run thành công, framework sẵn sàng **một phần**, chưa xác minh AMP và an toàn resume: `SHARED_TRAINING_FRAMEWORK_READY=NO` cho full run.

## 3. Dataset/tokenizer verification

Data ở `src/data/processed/{train,validation,test}.{en,vi}`; `src/data/tokenizer/spm_envi_bpe_8000.{model,vocab}` và `src/data/SHA256SUMS`. DataLoader thực chạy counts 131000/1553/1268, tokenization test PASS; IDs PAD=0 UNK=1 BOS=2 EOS=3, vocab 8000; `src/data/dataloader.py` returns batch-first, mask True=PAD, target shifted.

Kiểm tra SHA-256 byte: `.model` PASS; sáu data text và `.vocab` FAIL so manifest. Cả bảy khớp khi kiểm tra phụ sau CRLF→LF. Kết quả phù hợp với line endings Windows, không khẳng định checksum byte gốc PASS. D04 yêu cầu hash byte gốc là chuẩn chính; cần Tú xác nhận và xử lý cách checkout không chuyển dòng, không sửa dataset trong task. **DATA_PIPELINE_READY=NO** theo kiểm tra byte chính dù runtime PASS.

## 4. M2/M3 regression tests

Môi trường `.venv`, `PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`. `python -B -m tests.test_dataloader` PASS ba split/invalid inputs; `python -B -m tests.test_tokenizer` PASS. `python -B -m unittest tests.test_lstm_seq2seq tests.test_shared_decoding -v`: **25/25 PASS** (10 M2, 15 M3), 34.264s; LSTM V3 forward/backward PASS. Không có test M2/M3 FAIL.

## 5. Real Transformer integration

`python -B -m tests.test_decoding`: PASS trên CPU với `src/models/transformer.py` thật chưa huấn luyện: incremental step so forward, attention mask, beam=1 so greedy, beam=4, padded batch so từng câu, `forward(return_attn)`. Đây không đánh giá BLEU hay chất lượng mô hình; chưa test CUDA hoặc checkpoint đã train.

## 6. CPU/GPU environment

Python 3.11.16, PyTorch `2.14.1+cpu`, SentencePiece 0.2.3; `torch.version.cuda=None`, `torch.cuda.is_available()=False`. `nvidia-smi`: NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB, driver 610.78; hệ thống RAM 16.869.134.336 bytes (~15.71 GiB), ổ C còn 22.065.762.304 bytes (~20.55 GiB) khi kiểm tra. GPU vật lý hiện diện nhưng PyTorch CPU-only nên không có CUDA/FP16 AMP trong `.venv`; không suy ra VRAM đủ cho batch 64. Cần môi trường riêng với bản PyTorch CUDA tương thích driver và thư viện cần thiết, xác thực `torch.version.cuda`, `is_available`, GPU và dry-run AMP; không tự gỡ/cài lại `.venv`. GPU capability/AMP thực tế chưa xác minh.

## 7. Dry-run results

CPU, batch 1 (giảm để giới hạn tài nguyên), mỗi epoch tối đa 1 train + 1 validation batch, 2 epoch: `python -B -m src.train --model lstm --dry-run --device cpu --batch-size 1 --max-train-batches 1 --max-val-batches 1 --out local_artifacts/m4_validation --name m4_phase1_20261203_dry_a`. PASS: forward, CE smoothed, backward, gradient clip call (pre-clip grad norms 7.39 và 9.46), optimizer/scheduler steps, validation; train loss 9.2145→9.0615, validation 9.1835→9.3351. Best epoch 1. Các file `best.pt`, `last.pt`, `metrics.csv`, `run_info.json` đã tạo. Dry-run nạp lại cả hai và so validation loss PASS (best 9.1835, last 9.3351). Log grad norm là **trước clip**, không phải bằng chứng định lượng norm sau clip. Không kiểm thử CUDA/AMP do CPU-only.

## 8. Sanity training results

Dùng trực tiếp `SPECS['lstm']`, `train_epoch`, `evaluate` của framework, CPU batch đầu train cố định B=1, source `[1,14]`, target `[1,11]`, 5 optimizer steps, Adam 0.001 và clip 1.0, không dùng test set. Eval NLL trên batch cố định giảm **9.249074 → 0.324670**, gradient sau backward hữu hạn, embedding weight thay đổi; pre-clip norms 14.62, 13.95, 30.81, 28.73, 31.28. PASS cho khả năng học trên một mẫu, không chứng minh tổng quát hóa hoặc chất lượng dịch. Không lưu checkpoint sanity này.

## 9. Checkpoint and resume validation

Run riêng `m4_phase1_20261203_resume_a`: CPU B=1, mỗi epoch 1 train/1 val batch; CLI chạy `--epochs 1`, sau đó cùng args với `--epochs 2 --resume`. Log xác nhận nạp epoch 1, chạy epoch 2; CSV có hai dòng, best epoch 1 và bad_epochs tăng, training state được nạp qua code. **RESUME_VALIDATION=PASS** cho smoke thực tế; chưa chứng minh bitwise equivalence so uninterrupted hoặc resume CUDA.

Rủi ro đáng chú ý `src/train.py:175-184,223-227`: checkpoint lưu `args`, model, opt, sched, scaler, RNG Python/PyTorch/CUDA, epoch/best/bad, nhưng resume dùng `ck['args']` mà không so sánh với CLI hiện tại và không lưu/kiểm tra hash tokenizer hoặc dataset; các thay đổi cùng shape (đặc biệt tokenizer V1/V3 cùng vocab) có thể bị nạp mà không cảnh báo. Ví dụ batch-size, dropout, label-smoothing, seed, device/scheduler configuration mới không được xác minh so với args cũ; lr optimizer load từ checkpoint có thể khác tham số CLI báo trên console. Nếu `--resume` được yêu cầu mà `last.pt` thiếu, code báo rồi bắt đầu run mới (`src/train.py:183-184`), cần người chạy kiểm tra kỹ. Framework lưu args nhưng chưa tự kiểm tra compatibility hoặc pin code commit/artifact hash. Cần Đức bổ sung kiểm tra fail-closed (cho phép thay epochs có chủ đích), hash tokenizer `.model`, data/version, kiến trúc, optimizer/scheduler/AMP, version/code và seed trước resume; lỗi mismatch phải dừng rõ, không sửa code của Đức trong task. Chỉ nạp checkpoint do nhóm tin cậy vì `torch.load(..., weights_only=False)`.

## 10. Recommended full training configuration

Sau khi giải quyết blocker: LSTM Adam lr 0.001, clip 1.0, dropout 0.3, label smoothing 0.1, tối đa 30 epoch, patience 5, chọn best theo validation NLL, FP16 AMP trên GPU được xác minh; seed mặc định 42, batch mặc định 64 **chưa được chứng minh phù hợp 6 GiB**. Chạy GPU dry-run với batch nhỏ trước, đo peak VRAM và tăng batch có kiểm soát, ghi lại kích thước batch được nhóm đồng thuận. Không dùng test để chọn hyperparameters. Theo dõi seed, phiên bản, CUDA/driver, config, Git commit, SHA-256 byte của tokenizer/dataset và môi trường; kiểm tra đồng nhất trước resume.

Để đo peak CUDA đề xuất thêm instrumentation được Đức duyệt: `torch.cuda.reset_peak_memory_stats()` trước epoch hoặc run, `torch.cuda.synchronize()` tại ranh giới đo và ghi `torch.cuda.max_memory_allocated()` (kèm `max_memory_reserved()`), GPU model/version/batch/chiều dài; framework hiện không ghi peak. Với Colab/Kaggle có GPU, clone đúng commit, kiểm tra hash artifacts và cài environment CUDA độc lập; mount Drive hoặc lưu checkpoint định kỳ sang persistent storage, `--out` trỏ nơi bền vững, xác minh last/best, metrics và metadata trước/ sau ngắt phiên, chỉ resume sau khi xác thực cùng config/hash. Giải pháp không sửa framework được đưa ra như quy trình, không coi là bảo đảm fail-closed tự động. Chưa bắt đầu full run.

## 11. Remaining blockers and status

- **MAIN_SYNC_SUCCESS YES.**
- **DATA_PIPELINE_READY NO:** tests runtime PASS nhưng 7 file text không khớp SHA-256 byte; Tú cần xác nhận cách checkout/hash theo D04.
- **SHARED_TRAINING_FRAMEWORK_READY NO:** CPU smoke PASS, nhưng CUDA/AMP chưa xác minh và thiếu kiểm tra compatibility khi resume; cần Đức xử lý/xác nhận.
- **M2_REGRESSION_TESTS PASS; M3_REGRESSION_TESTS PASS; REAL_TRANSFORMER_INTEGRATION PASS** (CPU, model chưa train).
- **CPU_DRY_RUN PASS; CUDA_DRY_RUN BLOCKED; SANITY_TRAINING PASS; CHECKPOINT_VALIDATION PASS; RESUME_VALIDATION PASS** (phạm vi smoke như trên).
- **M4_TRAINING_READY NO; M4_FULL_TRAINING_COMPLETE NO.** Cần CUDA PyTorch trong môi trường riêng, dry-run AMP/VRAM, hash byte V3 và bảo vệ resume trước full training; kiểm tra early stopping thực tế nếu cần.


## 12. Cập nhật sửa CUDA resume

Trung cung cấp lỗi thực tế trên Colab T4 `TypeError: RNG state must be a torch.ByteTensor`. `src/train.py::set_rng_state` đã đưa CPU RNG và từng CUDA RNG state về CPU trước khi gọi các API khôi phục, không thay đổi logic training còn lại. Bản sửa và `tests/test_train_rng.py` nằm trong commit `f99e47b18a0185406d18645011942b61a388fb11`.

Kiểm thử sau sửa: M2 10/10 PASS, M3 15/15 PASS; RNG CPU chuỗi Python/PyTorch và test mock kiểm tra `.cpu()` từng state CUDA đều PASS; test CUDA checkpoint thực tế SKIPPED do PyTorch `2.14.1+cpu`. CPU resume qua CLI batch 1, một train/validation batch mỗi epoch: nạp checkpoint epoch 1 và hoàn thành epoch 2, metrics có hai dòng, PASS; run riêng `local_artifacts/m4_validation/m4_rngfix_20261203_a` bị Git bỏ qua. Không train đầy đủ. **CUDA RESUME = NOT VERIFIED**, cần chạy test GPU thật và resume probe Colab với commit mới.

Rủi ro fail-closed cho tokenizer/config vẫn tồn tại, cũng như checksum byte CRLF, AMP và batch GPU chưa xác minh. M4_TRAINING_READY vẫn NO cho tới khi các kiểm tra tương ứng thành công. Notebook và hướng dẫn Colab local được cập nhật SHA, guard vẫn yêu cầu CUDA resume probe PASS.

## 13. Cập nhật merge training và migration Colab

Ngày 03/12/2026: merge `origin/main` `bbe5a0b9ca214e9531818b3e3971749b4caad98c` vào Trung `f99e47b18a0185406d18645011942b61a388fb11` tạo training merge SHA `792976bd35ba72bef98a0b7e4fbacfab48ba0fb2`, không conflict. `src/train.py` giữ `.cpu()` cho RNG state và thêm guard early stopping trước epoch; kiến trúc/data/tokenizer/proposal không đổi. Notebook chung của Đức được giữ nguyên. Notebook LSTM pin training merge SHA, mặc định chọn run Drive đã biết; source thực tế run cũ và manifest/checkpoint phải được đọc trên Colab và xác minh trước migration, không ghi đè manifest.

Dataset/tokenizer, M2 (10), M3 (15), shared decoding Transformer và test Transformer mới PASS trên CPU; RNG CPU/mock PASS, CUDA test SKIPPED. CPU dry-run sau merge PASS; không xác nhận CUDA resume hoặc epoch thực tế trên Drive trong phiên local. Notebook đặt mọi xác nhận chạy training False, giữ batch 64 cố định cho run cũ và chỉ resume sau checksum, regression, GPU dry-run, resume probe, guard và xác nhận không có writer. Chi tiết trong `M4_COLAB_TRAINING_GUIDE.md` và notebook. **CUDA_RUNTIME_VERIFICATION=NOT_RUN; M4_FULL_TRAINING_COMPLETE=UNKNOWN** đối với run trên Drive; M4_TRAINING_READY=NO cho đến khi compatibility và GPU thực tế được kiểm tra.

**Xác minh bổ sung sau merge:** CPU resume trên bản sao checkpoint tiếp tục epoch 2→3 (metrics có thêm dòng 3); early-stop resume dùng bản sao checkpoint với `bad_epochs=5`, in thông báo đã dừng tại epoch 2 và không thêm dòng epoch 3. Cả hai PASS. Test Transformer mới chạy đủ 300 bước overfit trên batch giả nhỏ theo test của Đức: PASS; không liên quan checkpoint hoặc full training chính thức.
