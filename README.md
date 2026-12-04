# SD3.5 Flow Alignment & Preference Optimization Benchmark

Repository chuẩn hóa mã nguồn cho bộ thí nghiệm căn chỉnh (alignment) và điều hướng (steering) trên **Stable Diffusion 3.5 Medium** gồm **8 phương pháp**:
`base`, `flow_dpo`, `flow_grpo`, `dgpo`, `tdp`, `sr_flow_r1`, `sr_flow_r2`, và `rect_flow`.

## Cấu trúc thư mục

```text
.
├── .env                           # Biến môi trường (HF_TOKEN, AESTHETIC_WEIGHTS_PATH, ...)
├── README.md                      # Tài liệu tổng quan
├── pyproject.toml                 # Package metadata & CLI entry point
├── requirements.txt               # Danh sách thư viện phụ thuộc
├── notebook_kaggle/               # 10 Kaggle notebooks chạy độc lập (giữ nguyên SHA-256 gốc)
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
│   ├── README.md
│   ├── VALIDATION.md
│   └── build_manifest.json
├── data/                          # Prompt manifests chuẩn hóa dạng JSON
│   ├── eval_manifest.json
│   └── exclusion_manifests.json
├── experiment/                    # Package Python module hóa cho toàn bộ thí nghiệm
│   ├── config.py
│   ├── setup.py
│   ├── run.py
│   ├── baselines/                 # Cài đặt đầy đủ của 8 phương pháp + common.py
│   ├── core/                      # path, solver, latents, lora, rewards, utils
│   ├── models/                    # UnifiedFlowMatchingSteeringInterface, BaseSD3Model, registry
│   ├── evaluators/                # CLIP, Aesthetic v2, PickScore v1, HPSv2.1, LPIPS
│   └── pipeline/                  # generate, evaluate, report
└── tests/                         # Kiểm thử cấu trúc, manifest, protocol và CLI
    └── test_experiment_structure.py
```

## Cài đặt & chạy nhanh

```bash
pip install -r requirements.txt
pip install --no-deps hpsv2==1.2.0

# Xem danh sách method
python -m experiment.run --list-methods

# Kiểm tra cấu hình & prompt manifests trên CPU
python -m experiment.run --method flow_dpo --stage all --dry-validate

# Chạy kiểm thử
python3 -m unittest discover -s tests -v
```
