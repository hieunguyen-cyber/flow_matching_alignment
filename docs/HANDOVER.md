# Tài Liệu Bàn Giao Dự Án — SD3.5 Flow Alignment & Preference Optimization

**Phạm vi:** Bộ mã nguồn thực nghiệm và so sánh 8 phương pháp căn chỉnh (alignment) & điều hướng (steering) trên **Stable Diffusion 3.5 Medium** (`stabilityai/stable-diffusion-3.5-medium`), bao gồm cả bộ 10 Kaggle notebook chạy độc lập và package Python module hóa `experiment/`.

---

## 1. Tổng Quan Giao Thức Thực Nghiệm (Protocol)

| Thông số | Giá trị cố định |
|---|---|
| Mô hình nền | `stabilityai/stable-diffusion-3.5-medium` (`drop_t5=False`, đầy đủ CLIP-L + CLIP-G + T5) |
| Độ phân giải & Solver | `512×512`, `sampling_steps=20`, `rollout_steps=8`, `cfg=5.0`, FlowMatch Euler |
| Chính sách token | CLIP giữ mặc định 77 token; T5 `t5_max_length=512`, không lọc/cắt prompt ngầm |
| Tập đánh giá (`E1`) | 100 validation prompts + **200 test prompts** (`data/eval_manifest.json`) |
| Quy mô sinh ảnh | 200 prompt × 4 image seed (`[42, 43, 44, 45]`) = **800 ảnh / method / training seed** |
| Training seeds | `[2026, 2027, 2028]` (mặc định chạy 1 seed/session; đủ 3 seed × 8 method = 19.200 ảnh) |
| Dataset preference offline | `xzuyn/pickapic_v2_only_some` (`512` train + `128` validation, 0% trùng lặp với E1–E4) |
| Metric đánh giá | `hpsv2` (v2.1), `pickscore` (v1), `clip` (ViT-L/14), `lpips` diversity (AlexNet) |
| Kiểm định thống kê | Paired prompt-level bootstrap (`5000` resamples, 95% CI, win/tie/loss so với `base`) |
| `SOURCE_SHA256` gốc | `ca4dfbe6b25664f13312bf9730408d0dd5d2a0cb22220ab4d7422ebf6e61ffc1` |

---

## 2. Kiến Trúc Mã Nguồn

Repository được tổ chức thành 4 khu vực chính:

```text
.
├── HANDOVER.md                    # Tài liệu bàn giao này
├── README.md                      # Hướng dẫn cài đặt và chạy nhanh
├── .env                           # Template biến môi trường (HF_TOKEN, AESTHETIC_WEIGHTS_PATH, ...)
├── pyproject.toml                 # Khai báo package và CLI entry point `sd35-exp`
├── requirements.txt               # Phiên bản thư viện cố định khớp môi trường Kaggle
├── notebook_kaggle/               # 10 Kaggle notebooks độc lập (giữ nguyên SHA-256 gốc)
│   ├── 00_PREPARE_SHARED_CACHE.ipynb
│   ├── 01_BASE.ipynb
│   ├── 02_FLOW_DPO.ipynb
│   ├── 03_FLOW_GRPO.ipynb
│   ├── 04_DGPO.ipynb
│   ├── 05_TDP.ipynb
│   ├── 06_SR_FLOW_R1.ipynb
│   ├── 07_SR_FLOW_R2.ipynb
│   ├── 08_RECT_FLOW.ipynb
│   ├── 09_COMPARE_ALL_METHODS.ipynb
│   ├── build_manifest.json
│   ├── README.md
│   └── VALIDATION.md
├── data/                          # Prompt manifests chuẩn hóa dạng JSON
│   ├── eval_manifest.json         # E1-Human-Preference-Visual-Quality (100 val, 200 test)
│   └── exclusion_manifests.json   # Danh sách prompt loại trừ chống rò rỉ dữ liệu
├── experiment/                    # Package Python chính (34 modules)
│   ├── config.py                  # DEFAULT_PROTOCOL_CONFIG, SOURCE_SHA256, ExperimentConfig
│   ├── setup.py                   # SessionState, kiểm tra GPU, khởi tạo protocol, restore input, chuẩn bị cache
│   ├── run.py                     # CLI & programmatic runner (prepare / train / generate / score / report / all)
│   ├── baselines/                 # Cài đặt chi tiết 8 phương pháp + common.py + dispatcher
│   ├── core/                      # path, solver, latents, lora, rewards, utils
│   ├── models/                    # UnifiedFlowMatchingSteeringInterface, BaseSD3Model, CachedConditioningSD3
│   ├── evaluators/                # CLIPEvaluator, AestheticEvaluator, PickScoreEvaluator, HPSv2Evaluator, LPIPSEvaluator
│   └── pipeline/                  # generate.py, evaluate.py, report.py
└── tests/
    └── test_experiment_structure.py
```

### Chi tiết các nhóm module trong `experiment/`

| Module | Trách nhiệm chính |
|---|---|
| `experiment/config.py` | Lưu hằng số protocol gốc, danh sách 8 method, `ExperimentConfig`, loader đọc `data/*.json`. |
| `experiment/setup.py` | `SessionState`, kiểm tra phần cứng 2 GPU (`require_hardware`), xác thực `protocol.json`, ghép artifact từ run trước (`restore_input_runs`), encode full CLIP-L/G + T5 và xây VAE preference cache (`prepare_pairs_and_text`). |
| `experiment/run.py` | Giao diện CLI `python -m experiment.run` và hàm `run_experiment()` điều phối toàn bộ vòng đời `prepare -> train -> generate -> score -> report`. |
| `experiment/core/` | `path.py` (reverse-sigma linear path), `solver.py` (Euler step & CFG), `latents.py` (SD3.5 VAE scale `1.5305` / shift `0.0609`, `AuxiliaryVAE`), `lora.py` (`LoRALinear`, `disable_lora`, `SD35DenoiserWrapper`, checkpoint I/O), `rewards.py` (PickScore & CLIP+Aesthetic khả vi, `AuxiliaryReward`), `utils.py` (SHA-256, atomic JSON, VRAM cleanup, seeding, adapter check). |
| `experiment/models/` | Giao diện thống nhất `UnifiedFlowMatchingSteeringInterface`, `BaseSD3Model`, `CachedConditioningSD3` (không nạp 3 text encoder khi sinh ảnh), và `get_model()` registry. |
| `experiment/evaluators/` | Các evaluator chạy tách rời tuần tự (load → chấm → unload + clear VRAM) để tránh OOM trên T4×2. |
| `experiment/pipeline/` | `generate.py` (sinh ảnh kèm `receipt.json`, chống gián đoạn `incomplete_samples/`, sharding theo seed/slice/số ảnh mới), `evaluate.py` (chấm điểm 800 ảnh đủ receipt), `report.py` (paired prompt bootstrap). |

---

## 3. Chi Tiết 8 Phương Pháp (Baselines)

Tất cả 8 phương pháp nằm trong `experiment/baselines/` và được điều phối thống nhất qua `experiment/baselines/__init__.py`:

| # | Method | File cài đặt | Loại | Kiến trúc tham số | Cơ chế & Hyperparameter theo Protocol |
|---|---|---|---|---|---|
| 01 | `base` | `baselines/base.py` | Inference-only | Frozen SD3.5-Medium | Mô hình gốc không căn chỉnh ($\Delta v = 0$), làm mốc so sánh cho bootstrap. |
| 02 | `flow_dpo` | `baselines/flow_dpo.py` | Offline LoRA | `LoRALinear` (`rank=8`, `alpha=8.0`) | DPO trên cặp winner/loser từ `preference_cache.pt`, dùng `disable_lora` để tính $v_{\text{ref}}$ không tốn thêm VRAM. `steps=512`, `bs=1`, `grad_accum=4`, `lr=1e-5`, `beta=2000.0`. |
| 03 | `flow_grpo` | `baselines/flow_grpo.py` | Online LoRA (RL) | `LoRALinear` (`rank=8`, `alpha=8.0`) | SDE group rollouts (`group_size=2`, `rollout_steps=8`), chuẩn hóa advantage theo nhóm, micro-batched PPO replay (`subsample_steps=4`, `clip_eps=0.2`). Reward: PickScore v1. `steps=100`, `lr=1e-5`. |
| 04 | `dgpo` | `baselines/dgpo.py` | Online LoRA (RL) | `LoRALinear` (`rank=8`, `alpha=8.0`) | ODE group rollouts có CFG (`group_size=2`), cập nhật Direct Group Preference weighted loss với `disable_lora`. `steps=100`, `lr=1e-5`, `beta_dpo=100.0`. |
| 05 | `tdp` | `baselines/tdp.py` | Offline Sidecar | `TPDV4Model` + `Sidecar` (~1.2M params, Conv + ResBlock + SpatialCrossAttn) | Học trường điều hướng preference trực tiếp trên noisy latents ở không gian velocity, dùng hyperbolic radial bound ($\kappa=1.5$) và lịch `late`. `steps=256`, `bs=1`, `grad_accum=2`, `lr=5e-5`, inference `steering_scale=0.5`. |
| 06 | `sr_flow_r1` | `baselines/sr_flow_r1.py` | Inference-only Guidance | `SRFlowRegime1Model` (không train) | Tính gradient của reward khả vi theo clean lookahead $\hat{z}_0$ lúc sinh ảnh (`sr_mode='tangent_lookahead'`), chuẩn hóa RMS theo $\|v_{\text{base}}\|$ và chặn bán kính hyperbolic, cửa sổ thời gian `early_cosine` trên $[0.25, 0.90]$, `steering_scale=0.5`. |
| 07 | `sr_flow_r2` | `baselines/sr_flow_r2.py` | Amortized Sidecar Distillation | `SRFlowRegime2Model` + `AmortizedRewardSidecar` (dual-latent $[z_0, z_t]$ + Cross-Attn) | Thu thập `collect_steps=25` teacher gradient từ SR-Flow R1, sau đó distill sidecar bằng guarded cosine + RMS-MSE + kinetic loss. `steps=256`, `bs=1`, `lr=1e-4`, inference `steering_scale=0.5`. |
| 08 | `rect_flow` | `baselines/rect_flow.py` | Online LoRA (Zeroth-order + IPW) | `LoRALinear` (`rank=8`, `alpha=8.0`) | Ước lượng gradient hành động bằng antithetic finite difference ($\delta=0.05$) kết hợp hiệu chỉnh Bernoulli/IPW (`p_full=0.25`) giữa lookahead và full rollout, tối ưu qua `policy_loss`. `steps=100`, `lr=1e-5`. |

---

## 4. Các Công Việc Đã Thực Hiện

1. **Tách & bảo toàn bộ Kaggle notebooks (`notebook_kaggle/`)**:
   - Di chuyển toàn bộ 10 notebook tách từ `Flow_Alignment_SD35_NATIVE_FULL.ipynb` cùng `build_manifest.json`, `VALIDATION.md`, `README.md` vào `notebook_kaggle/`.
   - Xác minh toàn bộ 10/10 file khớp SHA-256 tuyệt đối với `build_manifest.json`.
2. **Thiết kế & chuẩn hóa package `experiment/`**:
   - Gỡ bỏ hoàn toàn các tên biến/hàm bị flatten (`ed_*__`, `fa_*__`) từ notebook sang kiến trúc module sạch gồm `config.py`, `setup.py`, `run.py`, `core/`, `models/`, `baselines/`, `evaluators/`, `pipeline/`.
   - Chuyển trạng thái toàn cục trong notebook sang đối tượng `SessionState` và `ExperimentConfig` rõ ràng, dễ kiểm thử và tái sử dụng.
   - Tách prompt manifests (`EVAL_MANIFEST`, `EXCLUSION_MANIFESTS`) ra file JSON độc lập trong `data/`.
3. **Cơ chế an toàn & chống mất dữ liệu cho session giới hạn thời gian**:
   - Quản lý soft budget (`SESSION_BUDGET_SECONDS=36000`), kiểm tra trước mỗi stage và giữa các ảnh.
   - Cơ chế `receipt.json` kèm SHA-256 cho từng ảnh, tự động cô lập ảnh gián đoạn vào `incomplete_samples/`, chỉ xuất `generation_manifest.json` và cho phép chấm điểm khi đủ đúng 800 ảnh hợp lệ.
   - Từ chối fail-closed nếu khác `protocol.json`, sai hash checkpoint/ảnh, hoặc phát hiện training dở dang (không giả lập resume optimizer).
4. **Đóng gói & kiểm thử tự động**:
   - Tạo `pyproject.toml`, `requirements.txt`, template `.env`, và bộ kiểm thử `tests/test_experiment_structure.py`.

---

## 5. Kết Quả Sơ Bộ & Trạng Thái Kiểm Thử

### 5.1. Kiểm tra đã hoàn tất và ĐẠT

| Hạng mục kiểm tra | Phạm vi | Kết quả |
|---|---|---|
| Kiểm tra CPU bộ 10 Kaggle notebooks (`VALIDATION.md`) | 10 notebooks, 311 code cells | **Đạt 10/10** (không lỗi cú pháp, qua schema `nbformat`, không dùng `exec`/`eval`) |
| Small-model trainer fixtures trên CPU (`VALIDATION.md`) | 6/6 trainable methods (`flow_dpo`, `flow_grpo`, `dgpo`, `tdp`, `sr_flow_r2`, `rect_flow`) | **Đạt 6/6** (cập nhật gradient, lưu checkpoint, nạp lại & kiểm tra trọng số khác 0) |
| Regression tests cho luồng tách session (`VALIDATION.md`) | Receipt resume, `MAX_NEW_IMAGES`, soft budget, từ chối thiếu ảnh/sai hash, merge input, sharding | **Đạt 13/13** |
| Unit tests cấu trúc & CLI package `experiment/` | `python3 -m unittest discover -s tests -v` | **Đạt 10/10** (SHA-256 notebooks, AST sạch, 8/8 baseline, manifest 100/200, protocol validation, CLI `--list-methods` & `--dry-validate`) |
| Kiểm tra tĩnh internal imports | Toàn bộ **34 module** trong `experiment/` | **Đạt 34/34** (không lỗi import hay symbol thiếu) |

### 5.2. Giới hạn hiện tại & Hạng mục cần chạy tiếp trên GPU

- **Chưa có điểm benchmark thực tế (HPSv2 / PickScore / CLIP / LPIPS)**: Các notebook tách và package `experiment/` mới được xác thực ở mức CPU validation, small-model fixtures và kiểm thử cấu trúc; **chưa chạy end-to-end với real SD3.5-Medium weights trên GPU T4×2**.
- **Tốc độ tham chiếu đã đo trước đó**: ~12,36 giây/ảnh (~2 giờ 45 phút cho 800 ảnh ở giai đoạn sinh ảnh; `sr_flow_r1` có thể chậm hơn do tính gradient reward ở mỗi bước).
- **Khuyến nghị chạy thực tế**: Với giới hạn 42.000 giây/session trên Kaggle, nên chạy tách stage (`train` → `generate` với `MAX_NEW_IMAGES=200` nếu cần → `score`) và lưu toàn bộ thư mục `sd35_native_full_v1` sau mỗi session.

---

## 6. Hướng Dẫn Bàn Giao & Vận Hành

### Bước 1: Cài đặt môi trường
```bash
pip install -r requirements.txt
pip install --no-deps hpsv2==1.2.0
```
Điền Hugging Face token vào file `.env` (`HF_TOKEN=hf_...`) hoặc export biến môi trường `HF_TOKEN`.

### Bước 2: Kiểm tra nhanh trên CPU (không cần GPU)
```bash
python3 -m unittest discover -s tests -v
python -m experiment.run --list-methods
python -m experiment.run --method flow_dpo --stage all --dry-validate
```

### Bước 3: Chạy thực nghiệm đầy đủ trên 2×GPU (T4×2)
```bash
# 1. Chuẩn bị shared cache (1 lần duy nhất cho mỗi protocol)
python -m experiment.run --stage prepare --run-root ./sd35_native_full_v1

# 2. Chạy từng method (có thể chạy song song trên các máy/session khác nhau)
python -m experiment.run \
  --method flow_dpo \
  --stage all \
  --seed 2026 \
  --input-run-roots /path/to/prepared/sd35_native_full_v1

# Hoặc tách riêng từng stage để kiểm soát thời gian session:
python -m experiment.run --method rect_flow --stage train --seed 2026 --input-run-roots /path/to/cache
python -m experiment.run --method rect_flow --stage generate --seed 2026 --max-new-images 200 --input-run-roots /path/to/prev
python -m experiment.run --method rect_flow --stage score --seed 2026 --input-run-roots /path/to/prev

# 3. Tổng hợp và bootstrap so sánh cả 8 method (chạy trên CPU)
python -m experiment.run \
  --stage report \
  --seed 2026 \
  --input-run-roots /path/m1 /path/m2 /path/m3 /path/m4 /path/m5 /path/m6 /path/m7 /path/m8
```

### Hoặc chạy trực tiếp trên Kaggle
Upload các notebook trong `notebook_kaggle/` theo hướng dẫn chi tiết tại `notebook_kaggle/README.md`.
