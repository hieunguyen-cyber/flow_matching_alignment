# SD3.5 Flow Alignment & Preference Optimization Benchmark

Repository chuẩn hóa mã nguồn cho bộ thí nghiệm căn chỉnh (alignment) trên **Stable Diffusion 3.5 Medium** với **`rect_flow`** là phương pháp chính cùng 4 baseline đối chiếu:
`base`, `flow_dpo`, `flow_grpo`, `dgpo`, và `rect_flow`.

## Cấu trúc thư mục

```text
.
├── .env                           # Biến môi trường (HF_TOKEN, AESTHETIC_WEIGHTS_PATH, ...)
├── README.md                      # Tài liệu tổng quan
├── pyproject.toml                 # Package metadata & CLI entry point
├── requirements.txt               # Danh sách thư viện phụ thuộc
├── data/                          # Prompt manifests chuẩn hóa dạng JSON
│   ├── eval_manifest.json
│   └── exclusion_manifests.json
├── experiment/                    # Package Python module hóa cho toàn bộ thí nghiệm
│   ├── config.py
│   ├── setup.py
│   ├── run.py
│   ├── baselines/                 # Cài đặt ReCT-Flow (main) + 4 baseline + common.py
│   ├── core/                      # path, solver, latents, lora, rewards, utils
│   ├── models/                    # UnifiedFlowMatchingSteeringInterface, BaseSD3Model, registry
│   ├── evaluators/                # CLIP, Aesthetic v2, PickScore v1, HPSv2.1, LPIPS
│   ├── pipeline/                  # generate, evaluate, report
│   └── notebook_kaggle/           # 7 Kaggle notebooks chạy độc lập
│       ├── 00_PREPARE_SHARED_CACHE.ipynb
│       ├── 01_BASE.ipynb
│       ├── 02_FLOW_DPO.ipynb
│       ├── 03_FLOW_GRPO.ipynb
│       ├── 04_DGPO.ipynb
│       ├── 08_RECT_FLOW.ipynb
│       ├── 09_COMPARE_ALL_METHODS.ipynb
│       ├── README.md
│       ├── VALIDATION.md
│       └── build_manifest.json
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
python -m experiment.run --method rect_flow --stage all --dry-validate

# Chạy kiểm thử
python3 -m unittest discover -s tests -v
```
