# ReCT-Flow trong downscale E1–E4

Đây là bản triển khai estimator của bản formulation ReCT-Flow, tích hợp vào suite `experiment_downscale` hiện có. Mặc định train LoRA online với scalar PickScore; không phải Diffusion-DPO, không học trực tiếp từ cặp preference và không có bảo đảm vượt baseline. SD1.5 là phép áp dụng cùng estimator cho DDIM; thử nghiệm flow matching đúng nghĩa là SD3.5-M với FlowMatchEuler. Hai backbone cần hai checkpoint được train riêng.

Tại mỗi iteration, chọn prompt, noise và bước `k`; rollout prefix theo policy hiện tại; perturb trạng thái kế tiếp bằng `±delta * epsilon`, `epsilon ~ N(0, I)`. Tính antithetic finite difference của reward proxy short cho cả hai nhánh, và với xác suất `p_full` tính thêm reward terminal trên suffix hiện tại. Gradient action là `g_short + B/p_full * (g_full - g_short)`. Sau đó lấy VJP qua **transition solver thực tế**, cập nhật LoRA một lần. `p_full` hiệu chỉnh estimator; `1/pi(k)` hiệu chỉnh chọn bước đều. Gradient là ước lượng của action-value đã Gaussian smoothing, không phải khẳng định gradient không bias của reward gốc. AdamW, gradient clipping và finite delta có thể thay đổi update thực tế.

## Chuẩn bị

Chạy từ thư mục gốc repo, trong môi trường cài dependencies của suite và `diffusers`, `transformers`, `accelerate`, `datasets`, PyTorch CUDA. Cần quyền truy cập/download model SD1.5, SD3.5-Medium và PickScore; model SD3.5 có thể yêu cầu chấp nhận điều khoản và đăng nhập Hugging Face. SD3.5 được load không có T5 theo cấu hình downscale hiện tại. Không có checkpoint hay kết quả chạy thật nào được cung cấp sẵn. VRAM, runtime và khả năng chạy trên T4 chưa được xác minh; train dùng cả backbone và reward model, có thể cần GPU lớn hơn.

Tạo tập prompt train ngoài các manifest E1–E4 (streaming Pick-a-Pic, yêu cầu truy cập dataset):

```bash
python -m experiment_downscale.prepare_rect_prompts \
  --output data/rect_train_prompts.json --count 256
```

Có thể thay bằng JSON danh sách các object `{"id": "...", "prompt": "..."}` hoặc `{"prompts": [...]}`; trainer từ chối prompt trùng văn bản chuẩn hóa với manifest benchmark. Việc lọc prompt không bảo đảm dataset reward/pretraining hoàn toàn độc lập với benchmark.

## Train

```bash
python -m experiment_downscale.train_rect_flow \
  --family sd15 --train-prompts data/rect_train_prompts.json \
  --output checkpoints/rect_flow/best.pt --iterations 100 --seed 2026

python -m experiment_downscale.train_rect_flow \
  --family sd35 --model-id stabilityai/stable-diffusion-3.5-medium \
  --train-prompts data/rect_train_prompts.json \
  --output checkpoints_sd35/rect_flow/best.pt --iterations 100 --seed 2026
```

Mặc định 512px, 20 bước, CFG=5, rank 8, `delta=0.05`, `p_full=0.25`. Các số là điểm khởi đầu để pilot, không khẳng định đã tối ưu. `best.pt` là **checkpoint iteration cuối**, tên được giữ tương thích với template; không có best/early stopping theo validation. Kèm theo là `best.history.json` và `best.manifest.json` với cấu hình, hash, số reward queries, thời gian và peak memory train. Nên train ít nhất 3 seed độc lập, dùng validation chọn hyperparameter trước khi đánh giá test.

## Chạy E1–E4

```bash
python -m experiment_downscale.pipelines.master_run_downscale \
  --mode downscale --experiments e1,e2,e3,e4 \
  --output_dir results/rect_downscale_seed2026 \
  --checkpoints_dir checkpoints \
  --e3-rect-checkpoint checkpoints_sd35/rect_flow/best.pt \
  --baselines base diffusion_dpo linear_dpo pnapo pc_flow flow_chef tpd sr_flow_r1 sr_flow_r2 rect_flow \
  --sampler ddim
```

Đường dẫn output phải mới/rỗng: không merge summary cũ hoặc sử dụng lại ảnh cache. Cần checkpoint hoặc model phù hợp cho từng baseline trong repo; kiểm tra riêng provenance và xác nhận baseline thực sự hoạt động trước khi diễn giải. Nếu chỉ muốn thử đường chạy ReCT trước, thay `--baselines ...` bằng `--baselines base rect_flow`. E1, E2, E4 dùng SD1.5; E3 chỉ chạy `sd35_base` và `sd35_rect_flow` vì cần checkpoint SD3.5 tương ứng cho các baseline khác. Code cũ từng map `sd35_flow_grpo` về base nên nhánh đó hiện từ chối chạy thật thay vì trả kết quả giả.

E1 tính metric chất lượng và các so sánh paired; E2 chạy fidelity và diversity; E3 so trên backbone SD3.5-M; E4 đo latency/VRAM suy luận theo template, **không phải** chi phí training. Cần cộng thêm thời gian GPU, peak memory và số query trong manifest train khi so compute. PickScore được dùng để train nên PickScore E1 không phải đánh giá độc lập; ưu tiên thêm reward/evaluator giữ riêng và human preference. E2 GenEval cần dependencies/model detector như template gốc.

Để so với DPO/steer một cách có ý nghĩa, chạy lại các baseline trên cùng backbone, prompt, seed, CFG, số bước, evaluator và scheduler DDIM. Kết quả SD1.5 dùng DDIM không thể gộp trực tiếp với các kết quả cũ dùng scheduler khác. Flow Euler SD3.5 là scheduler khác và được báo trong E3 riêng. Các baseline có thể dùng feedback, budget và nguồn checkpoint khác nhau; không suy ra ưu thế phương pháp chỉ từ cùng số iteration. E3 là train lại trên kiến trúc thứ hai, không phải chuyển nguyên checkpoint SD1.5 sang SD3.5.

## Kiểm tra nhanh

```bash
python -m pytest -q tests/test_rect_flow.py
```

Test CPU bao gồm đẳng thức correction, kiểm tra Monte Carlo, VJP qua solver, chặn trùng prompt và định tuyến bốn pipeline với mocks. Chúng không thay thế chạy end-to-end thật với model, evaluator và GPU. Bộ benchmark chủ động chặn xuất điểm giả từ `--dry_run`; không coi dry-run là kết quả thí nghiệm.
