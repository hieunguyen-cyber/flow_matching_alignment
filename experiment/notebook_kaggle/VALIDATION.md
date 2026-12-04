# Kiểm tra bộ notebook tách theo method

Ngày kiểm tra: 26/11/2026.

Nguồn: `Flow_Alignment_SD35_NATIVE_FULL.ipynb`. SHA-256:
`f08694b0a95a5a297af22a1fbf4f32f7e26220a504f245921782715c8b996ab7`.

## Kết quả

- Cả **10 notebook**, tổng **311 code cell**, chạy hoàn chỉnh ở chế độ CPU
  validation trong process độc lập. Các stage GPU được bỏ qua bằng cấu hình,
  không sinh benchmark score hoặc kết quả thay thế.
- Cả **6 trainer** (flow_dpo, flow_grpo, dgpo, tdp, sr_flow_r2, rect_flow) thực hiện thành công một bước cập nhật
  mô hình nhỏ trên CPU, tạo checkpoint và kiểm tra nạp lại/trọng số thay đổi.
  Đây là fixture kiểm tra wiring và gradient, không phải chất lượng SD3.5.
- **13 regression test** đạt: tiếp tục sinh theo receipt; giới hạn số ảnh mới;
  dừng trước ảnh mới khi hết soft budget; không chấm thiếu ảnh; chỉ tạo full
  manifest khi đủ ảnh; giữ hash manifest cũ khi chạy lại; từ chối receipt sai
  danh tính/protocol và ảnh bị thay đổi; giữ output của ảnh gián đoạn; nhập các
  output tương thích và từ chối xung đột; chia shard giữ nguyên bộ đánh giá.
- So sánh AST với notebook gốc xác nhận các hàm/class được giữ lại không đổi
  phép tính. Ngoại lệ có chủ đích: dispatcher chỉ chọn một trainer; điều phối
  `prepare_pairs_and_text` và `execute_generate` thêm kiểm tra thời gian/receipt.
  Model registry được thu hẹp cho method được chọn. Mỗi notebook chỉ có trainer
  của chính method đó.
- Mọi notebook qua schema nbformat và kiểm tra cú pháp. Không có `exec`, `eval`,
  `compile`, `writefile` hoặc import module dự án trong luồng notebook.
- CONFIG, prompt manifests và hash protocol thuật toán gốc được giữ để dùng lại
  output khớp danh tính. Lần chạy mới ghi thêm hash code tách và versions.

## Giới hạn

Chưa chạy các notebook tách end-to-end với real SD3.5 weights trên T4×2. Không
cam kết một method hoàn thành trong 42.000 giây. Mốc mặc định 36.000 giây là soft
budget: kiểm tra giữa hai ảnh và trước stage, không ngắt một ảnh/train/scorer
đang thực thi và không cung cấp optimizer resume cho training bị gián đoạn.
Scoring chỉ chạy sau khi đủ 800 ảnh của method và còn đủ thời gian dự trữ.

Bản notebook gốc được giữ nguyên. Warning CLIP 77 token và chính sách T5 512
không thay đổi. Không thay thuật toán, ngân sách train, prompt hay số ảnh để làm
cho benchmark chạy nhanh hơn.

## Lệnh tái kiểm tra trong repository

```bash
python scripts/build_sd35_split.py
python -m pytest -q tests/test_sd35_split.py
python scripts/smoke_sd35_split.py --with-trainer-fixtures
```
