# Phân Tích Lý Thuyết Toàn Diện: Phân Nhóm Baseline, Khai Thác Gap & Nền Tảng Toán Học Của ReCT-Flow

> **Mục tiêu tài liệu:**
> 1. **Phân nhóm toàn bộ 15 baseline** trong `experiment/baselines/` dựa trên **nền tảng lý thuyết toán học** cốt lõi.
> 2. **Nhóm các baseline theo từng khoảng trống (Gap)** mà **ReCT-Flow** giải quyết, làm rõ nguyên nhân toán học của từng Gap.
> 3. **Dẫn xuất (derive), chứng minh (prove) và hình thức hoá (formulate)** toàn bộ hệ thống toán học và thuật toán của **ReCT-Flow** xuất phát trực tiếp từ các Motivation và Gap đã chỉ ra.
>
> **Kiến trúc tham chiếu:** Stable Diffusion 3.5-Medium (MMDiT 2.5B tham số, 16 kênh latent, quy ước reverse-$\sigma$ của `FlowMatchEulerDiscreteScheduler`, $D = 16 \times 64 \times 64 = 65{,}536$ ở độ phân giải $512 \times 512$).

---

## Mục lục

1. [Bài toán Căn chỉnh Flow Matching & Quy ước Toán học Chuẩn](#1-bài-toán-căn-chỉnh-flow-matching--quy-ước-toán-học-chuẩn)
2. [Phần I: Phân nhóm Toàn bộ 15 Baseline theo Nền tảng Lý thuyết](#2-phần-i-phân-nhóm-toàn-bộ-15-baseline-theo-nền-tảng-lý-thuyết)
3. [Phần II: Phân tích Gap — Nhóm các Baseline theo từng Gap mà ReCT-Flow Giải quyết](#3-phần-ii-phân-tích-gap--nhóm-các-baseline-theo-từng-gap-mà-rect-flow-giải-quyết)
4. [Phần III: Dẫn xuất, Formulation & Hệ thống Chứng minh Toán học của ReCT-Flow](#4-phần-iii-dẫn-xuất-formulation--hệ-thống-chứng-minh-toán-học-của-rect-flow)
5. [Thuật toán Hoàn chỉnh & Đối chiếu Mã nguồn](#5-thuật-toán-hoàn-chỉnh--đối-chiếu-mã-nguồn)
6. [Biên giới Lý thuyết & Lưu ý Triển khai](#6-biên-giới-lý-thuyết--lưu-ý-triển-khai)

---

## 1. Bài toán Căn chỉnh Flow Matching & Quy ước Toán học Chuẩn

### 1.1. Conditional Flow Matching dưới Quy ước Reverse-$\sigma$

Trên không gian latent $\mathcal{X} = \mathbb{R}^D$, gọi $x_{\text{data}} \sim p_{\text{data}}$ là latent sạch của ảnh và $x_{\text{noise}} \sim p_1 = \mathcal{N}(0, \mathbf{I}_D)$ là nhiễu tiên nghiệm chuẩn. Theo quy ước **reverse-$\sigma$** (`experiment/core/path.py`), đường nội suy tuyến tính nối dữ liệu sạch ($\sigma = 0$) và nhiễu thuần ($\sigma = 1$) là:
$$
x_\sigma = (1 - \sigma) x_{\text{data}} + \sigma x_{\text{noise}}, \qquad \sigma \in [0, 1].
$$
Trường vận tốc mục tiêu (target velocity) theo $\sigma$ là:
$$
u(x_\sigma \mid x_{\text{data}}, x_{\text{noise}}) = \frac{d x_\sigma}{d \sigma} = x_{\text{noise}} - x_{\text{data}}.
$$
Mô hình nền SD3.5-Medium tham số hoá trường vận tốc $v_\theta(x_\sigma, \sigma, c)$ điều kiện theo prompt $c$ bằng mục tiêu Conditional Flow Matching (CFM):
$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{\sigma, x_{\text{data}}, x_{\text{noise}}, c} \left[ \left\| v_\theta(x_\sigma, \sigma, c) - (x_{\text{noise}} - x_{\text{data}}) \right\|_2^2 \right].
$$

### 1.2. Bộ giải ODE Rời rạc & Bài toán Tối ưu Phần thưởng Terminal

Cho lưới mức nhiễu giảm nghiêm ngặt $1 = \sigma_0 > \sigma_1 > \dots > \sigma_K = 0$ với bước nhảy âm $\Delta \sigma_k = \sigma_{k+1} - \sigma_k < 0$. Với Classifier-Free Guidance (CFG) tỷ lệ $s_{\text{cfg}} \ge 1$ (`experiment/core/solver.py`):
$$
v_\theta^{\text{cfg}}(x_k, \sigma_k, c) = v_\theta(x_k, \sigma_k, \emptyset) + s_{\text{cfg}} \Big( v_\theta(x_k, \sigma_k, c) - v_\theta(x_k, \sigma_k, \emptyset) \Big).
$$
Toán tử chuyển trạng thái Euler tại bước $k \in \{0, \dots, K-1\}$ là:
$$
x_{k+1} = F_k(x_k; \theta, c) \triangleq x_k + \Delta \sigma_k \, v_\theta^{\text{cfg}}(x_k, \sigma_k, c) = x_k - |\Delta \sigma_k| \, v_\theta^{\text{cfg}}(x_k, \sigma_k, c).
$$
Quỹ đạo sinh ảnh từ $x_0 \sim \mathcal{N}(0, \mathbf{I}_D)$ là phép hợp thành $K$ bước $x_K(\theta; x_0, c) = (F_{K-1} \circ \dots \circ F_0)(x_0)$, đi qua bộ giải mã VAE đóng băng $\mathcal{D}$ để tạo ảnh $\mathcal{I}_K = \mathcal{D}(x_K)$.

Cho hàm phần thưởng vô hướng $R(\mathcal{I}, c) \in \mathbb{R}$ (có thể không khả vi / hộp đen), bài toán căn chỉnh lý tưởng là cực đại hoá phần thưởng kỳ vọng ở trạng thái kết thúc:
$$
\max_{\theta \in \Theta} \; J(\theta) \triangleq \mathbb{E}_{c \sim p(c), \, x_0 \sim \mathcal{N}(0, \mathbf{I}_D)} \Big[ R\big(\mathcal{D}(x_K(\theta; x_0, c)), \, c\big) \Big].
$$

---

## 2. Phần I: Phân nhóm Toàn bộ 15 Baseline theo Nền tảng Lý thuyết

Dựa trên **cơ chế toán học cốt lõi** dùng để giải quyết bài toán trên, toàn bộ 15 baseline trong `experiment/baselines/` được phân thành **Nhóm 0 (Tham chiếu)** và **5 Nhóm Lý thuyết Chính**:

```text
                        [ 15 Baselines trong Benchmark SD3.5 ]
                                          │
   ┌──────────────┬───────────────┬───────┴───────┬───────────────┬──────────────┐
   ▼              ▼               ▼               ▼               ▼              ▼
[Nhóm 0]      [Nhóm I]        [Nhóm II]       [Nhóm III]      [Nhóm IV]      [Nhóm V]
Base ODE      Velocity-Space  Fokker-Planck   Test-Time       Decoupled      OT Coupling &
(Frozen)      DPO / Implicit  Stochastic RL   Posterior       Auxiliary      Self-Distilled
              Reward Bounds   (ODE -> SDE)    Tilting         Field / Cls    Flow Maps
• base        • flow_dpo      • flow_grpo     • flowchef      • pfm          • alignflow
              • linear_dpo                    • ogfm          • pc_diffusion • fmrg
              • pnapo                         • fk_flow                      • mfm
              • dgpo                          • steering_field
```

---

### Nhóm 0: Mô hình Nền Tham chiếu (`base`)
- **Nền tảng lý thuyết:** Tích phân tất định Probability Flow ODE của trường vận tốc CFM tiền huấn luyện $v_{\theta_{\text{ref}}}^{\text{cfg}}$ (không căn chỉnh thêm). Đóng vai trò phân phối tham chiếu $p_{\text{ref}}$ trong mọi bài toán KL-regularized alignment.

---

### Nhóm I: Tối ưu hoá Sở thích Trực tiếp trên Sai số Vận tốc (Velocity-Space DPO & Variational Bounds)
- **Baseline thuộc nhóm:** `flow_dpo`, `linear_dpo`, `pnapo`, `dgpo`.
- **Nền tảng toán học chung:**
  Xuất phát từ bài toán RL điều chuẩn KL:
  $$
  \max_\pi \mathbb{E}_{x \sim \pi}[R(x, c)] - \beta \, D_{\mathrm{KL}}(\pi(\cdot \mid c) \,\|\, \pi_{\text{ref}}(\cdot \mid c)),
  $$
  nghiệm tối ưu dạng đóng thoả mãn $R(x, c) = \beta \log \frac{\pi^*(x \mid c)}{\pi_{\text{ref}}(x \mid c)} + Z(c)$. Thay vào mô hình Bradley–Terry cho cặp $(x^w \succ x^l \mid c)$, ta cần tính tỷ số log-likelihood $\log \frac{p_\theta(x)}{p_{\text{ref}}(x)}$.  
  Tuy nhiên, với Continuous Normalizing Flow, công thức đổi biến tức thời $\log p_\theta(x_{\text{data}}) = \log p_1(x_{\text{noise}}) + \int_0^1 \operatorname{div}(v_\theta)\,d\sigma$ đòi hỏi tính vết Jacobian bất khả thi ở chiều $D = 65{,}536$. Các phương pháp Nhóm I khắc phục bằng cách thay $-\log p_\theta(x)$ bằng **chặn biến phân dựa trên sai số bình phương vận tốc (velocity tracking error)**:
  $$
  \mathcal{E}_\theta(x, \sigma) = \frac{1}{D}\big\| v_\theta(x_\sigma, \sigma, c) - (x_{\text{noise}} - x) \big\|_2^2.
  $$
- **Đặc trưng phân biệt từng baseline:**
  1. **`flow_dpo`** (`experiment/baselines/flow_dpo.py`): Học offline trên cặp tĩnh $(x^w, x^l, c)$, tối ưu hàm mất mát logistic $-\log \sigma_{\text{sig}}(\beta [(\mathcal{E}_{\text{ref}}^w - \mathcal{E}_{\text{ref}}^l) - (\mathcal{E}_\theta^w - \mathcal{E}_\theta^l)])$ với $\theta_{\text{ref}}$ cố định.
  2. **`linear_dpo`** (`experiment/baselines/linear_dpo.py`): Thay hàm logistic phi tuyến (dễ bão hoà gradient) bằng trọng số hữu dụng tuyến tính bị chặn $\omega'(\Delta D_\theta) = \operatorname{clip}(0.2\bar{\beta}\Delta D_\theta + 0.5, \eta, 1.0)$ đặt dưới toán tử stop-gradient, kết hợp cập nhật $\theta_{\text{ref}} \leftarrow \gamma\theta_{\text{ref}} + (1-\gamma)\theta$ theo EMA.
  3. **`pnapo`** (`experiment/baselines/pnapo.py`): Khắc phục việc trộn nhiễu $x_{\text{noise}}$ ngẫu nhiên ở Flow-DPO bằng cách tự sinh cặp từ $\pi_{\text{ref}}$ và **lưu vết chính xác nhiễu gốc** $(x_{\text{noise}}^w, x_{\text{noise}}^l)$, kết hợp hệ số điều chuẩn động $\beta(\delta_r, n) = \beta \tanh(\delta_r/2) g(n)$.
  4. **`dgpo`** (`experiment/baselines/dgpo.py`): Chuyển sang sinh nhóm $G$ mẫu **online** bằng ODE tất định có CFG, phân hoạch $\mathcal{G}^+ / \mathcal{G}^-$ theo advantage $A_i$, rồi quay lại tối ưu biên sai số vận tốc kiểu DPO tại một mức $\sigma$ ngẫu nhiên (với `cfg=1.0`).

---

### Nhóm II: Tối ưu Chính sách Ngẫu nhiên qua Đối ngẫu Fokker–Planck (`flow_grpo`)
- **Baseline thuộc nhóm:** `flow_grpo`.
- **Nền tảng toán học:**
  Vì Flow ODE tất định có phân phối chuyển tiếp là hàm Dirac $\delta(x_{k+1} - F_k(x_k))$ nên không tồn tại mật độ $\log \pi_\theta(x_{k+1} \mid x_k)$ để lấy đạo hàm Policy Gradient. Nhóm II sử dụng **tính đối ngẫu Fokker–Planck**: bất kỳ ODE nào sinh phân phối biên $p_\sigma(x)$ đều có thể chuyển sang SDE tương đương biên:
  $$
  d x_\sigma = \left[ v_\theta(x_\sigma, \sigma, c) - \frac{1}{2} g(\sigma)^2 \nabla_{x_\sigma} \log p_\sigma(x_\sigma) \right] d\sigma + g(\sigma) \, dW_\sigma,
  $$
  trong đó hàm score $\nabla_{x_\sigma}\log p_\sigma(x_\sigma)$ được biểu diễn giải tích qua $v_\theta$ và đường nội suy tuyến tính. Rời rạc hoá Euler–Maruyama tạo thành nhân chuyển tiếp Gaussian $\pi_\theta(x_{k+1} \mid x_k) = \mathcal{N}(\mu_\theta(x_k, \sigma_k), \sigma_{\text{noise},k}^2 \mathbf{I}_D)$, cho phép tính chính xác $\log$-ratio $\rho_{i,k}(\theta)$ để tối ưu **PPO clipped surrogate** với advantage chuẩn hoá nhóm $A_i = (r_i - \bar{r})/(\operatorname{std}(r) + \varepsilon)$ và phạt KL dạng đóng.

---

### Nhóm III: Dẫn hướng & Nghiêng Phân phối Hậu nghiệm tại Thời điểm Suy luận (Test-Time Guidance & Posterior Tilting)
- **Baseline thuộc nhóm:** `flowchef`, `ogfm`, `fk_flow`, `steering_field`.
- **Nền tảng toán học chung:**
  Giữ nguyên hoàn toàn trọng số backbone $\theta_{\text{ref}}$ (không huấn luyện). Mục tiêu là lái phân phối sinh về **phân phối nghiêng theo năng lượng (energy-tilted target)** $p_{\text{tilted}}(x_0) \propto p_0(x_0) \exp(\beta R(x_0))$ tại thời điểm suy luận bằng cách biến đổi trạng thái $x_\sigma$ hoặc trường vận tốc $v_\sigma$:
  1. **`flowchef`** (`experiment/baselines/flowchef.py`): Điều khiển trong không gian trường vận tốc bằng nguyên lý **gradient-skipping** — ngắt đồ thị autograd qua MMDiT ($\operatorname{sg}(u_\theta)$), chỉ lấy đạo hàm của reward qua phép dự phóng 1 bước $\widehat{x}_0 = x_\sigma - \sigma \operatorname{sg}(u_\theta)$ để cập nhật $x_\sigma \leftarrow x_\sigma + s'\nabla_{x_\sigma} R(\mathcal{D}(\widehat{x}_0))$, rồi dùng lại $u_\theta$ cho bước Euler.
  2. **`ogfm`** (`experiment/baselines/ogfm.py`): Dựa trên xấp xỉ phân phối hậu nghiệm $p_{0|\sigma}(x_0 \mid x_\sigma)$ qua ma trận hiệp phương sai điều kiện $\Sigma_{0|\sigma}$:
     - $g^{\text{cov-A}}$: Giả sử hiệp phương sai đẳng hướng, không backprop qua $u_\theta$;
     - $g^{\text{cov-G}}$: Dùng $\Sigma_{0|\sigma} = \frac{\sigma^2}{1-\sigma}\frac{\partial \widehat{x}_0}{\partial x_\sigma}$ (đòi hỏi backprop qua $u_\theta$);
     - $g^{\text{sim-MC}}$: Lấy mẫu Monte Carlo cục bộ quanh $\widehat{x}_0$ và tính trọng số softmax của reward (không cần $\nabla R$).
  3. **`fk_flow`** (`experiment/baselines/fk_flow.py`): Kết hợp SDE bảo toàn biên (với lịch phương sai GoFlow $g(\sigma)^2 = \eta_0^2 \sigma$ triệt tiêu kỳ dị $1/\sigma$) và **Sequential Monte Carlo (SMC)** đa hạt theo công thức Feynman–Kac: đánh giá thế năng $\log G$ trên lookahead $\widehat{x}_0$ để tái lấy mẫu (multinomial resampling) các hạt có reward cao.
  4. **`steering_field`** (`experiment/baselines/steering_field.py`): Giải bài toán tối ưu lồi bậc hai tại mỗi bước ODE:
     $$
     \min_v \; \|v - v_{\text{src}}\|_2^2 + \mu \|v - v_{\text{tar}}\|_2^2 - \lambda \|v - v_{\text{away}}\|_2^2, \qquad 1 + \mu - \lambda > 0,
     $$
     thu được nghiệm đóng $v^* = v_{\text{src}} + \frac{\mu}{1+\mu-\lambda}(v_{\text{tar}} - v_{\text{src}}) - \frac{\lambda}{1+\mu-\lambda}(v_{\text{away}} - v_{\text{src}})$ để kéo quỹ đạo về khái niệm tích cực và đẩy xa khái niệm tiêu cực.

---

### Nhóm IV: Học Trường Vận tốc Phụ trợ & Bộ Phân loại Sở thích Tách rời (Decoupled Auxiliary Networks)
- **Baseline thuộc nhóm:** `pfm`, `pc_diffusion`.
- **Nền tảng toán học chung:**
  Đóng băng hoàn toàn MMDiT gốc và chuyển toàn bộ bài toán căn chỉnh sang một mạng nơ-ron nhỏ tách rời học từ tập cặp sở thích $(x^w, x^l, c)$:
  1. **`pfm`** (`experiment/baselines/pfm.py`): Học một mạng CFM phụ trợ $v_\phi(t, y \mid c)$ trực tiếp trong không gian latent sạch để vận chuyển phân phối mẫu bị từ chối $y^-$ sang phân phối mẫu được ưa thích $y^+$ ($y_t = t y^+ + (1-t)y^- + \sigma_{\text{cfm}}\epsilon$). Lúc suy luận, chạy xong ODE của SD3.5 rồi tích phân tiếp ODE của $v_\phi$.
  2. **`pc_diffusion`** (`experiment/baselines/pc_diffusion.py`): Học một bộ phân loại sở thích phụ thuộc thời gian $S_\phi(x_\sigma, \sigma, c) \in (0, 1)$ không cần mô hình tham chiếu bằng sai phân log-xác suất dọc quỹ đạo, sau đó dẫn hướng bằng gradient của bộ phân loại: $x_{\text{next}} = x_{\text{base,next}} + \gamma \sigma^2 \nabla_{x_\sigma}\log S_\phi(x_\sigma, \sigma, c)$.

---

### Nhóm V: Tái cấu trúc Khớp nối Vận chuyển Tối ưu & Bản đồ Dòng chảy / Doob $h$-Transform (`alignflow`, `fmrg`, `mfm`)
- **Baseline thuộc nhóm:** `alignflow`, `fmrg`, `mfm`.
- **Nền tảng toán học chung:**
  Tác động vào cấu trúc hình học của ánh xạ vận chuyển (transport map) hoặc toán tử tích phân nhiều bước (Flow Map):
  1. **`alignflow`** (`experiment/baselines/alignflow.py`): Giải bài toán **Vận chuyển Tối ưu Bán rời rạc (Semi-Discrete Optimal Transport — SDOT)** để tìm vector đối ngẫu $g$ xác định các tế bào Laguerre, ghép cặp từng nhiễu $x_{\text{noise}}$ với điểm dữ liệu ưu tiên $x_w^m$ gần nhất theo chi phí cực tiểu, rồi fine-tune LoRA bằng CFM chuẩn trên các cặp OT này.
  2. **`fmrg`** (`experiment/baselines/fmrg.py`): Tự chưng cất LoRA thành **Flow Map** hai thời điểm $X_{\sigma,\tau}(x) = x + (\tau-\sigma)v_\theta(x,\sigma,\tau)$ thoả mãn điều kiện nửa nhóm (semigroup consistency), sau đó dùng điều khiển tối ưu tất định (FMRG-J qua Jacobian Flow Map hoặc FMRG-E qua Euclidean gradient trên $X_{\sigma,0}(x)$) kèm early-stopping.
  3. **`mfm`** (`experiment/baselines/mfm.py`): Sử dụng công thức hậu nghiệm giải tích **GLASS** (kết hợp hai mức nhiễu $\sigma, \sigma_{\text{ctx}}$ qua thống kê đủ $S$) để chưng cất và ước lượng **Doob's $h$-transform** $\nabla V_\sigma(x) = \nabla_x \log \mathbb{E}[e^{R(x_0)} \mid x_\sigma]$ (dạng gradient-free MFM-GF hoặc gradient-based MFM-G), đồng thời đề xuất hàm mất mát off-policy không chệch MFM-FT để tinh chỉnh trường vận tốc.

---

## 3. Phần II: Phân tích Gap — Nhóm các Baseline theo từng Gap mà ReCT-Flow Giải quyết

Khi đối chiếu trực tiếp 15 baseline với mục tiêu tối ưu phần thưởng terminal $J(\theta) = \mathbb{E}[R(\mathcal{D}(x_K(\theta)), c)]$ trên quỹ đạo Flow ODE thực tế, ta nhận diện **6 Gap cấu trúc cốt lõi**. Dưới đây là phân nhóm các baseline theo từng Gap và cơ chế **ReCT-Flow** lấp đầy từng Gap đó:

### Gap 1: Đứt gãy Gán công trạng theo Quỹ đạo & Sai lệch Mục tiêu Đại diện (Trajectory Credit-Assignment Break & Surrogate Mismatch)
- **Các baseline mắc phải:** `flow_dpo`, `linear_dpo`, `pnapo`, `dgpo` (Nhóm I), `pfm`, `pc_diffusion` (Nhóm IV), `alignflow` (Nhóm V).
- **Bản chất Gap:** Các phương pháp này không truyền tín hiệu đạo hàm của phần thưởng terminal $R(\mathcal{D}(x_K), c)$ qua toán tử chuyển trạng thái $F_k$ của bộ giải ODE. Thay vào đó, chúng tối ưu sai số vận tốc tĩnh $\|v_\theta(x_\sigma, \sigma) - u\|_2^2$ tại từng điểm $\sigma$ rời rạc (hoặc trên ảnh cuối được re-noise với `cfg=1.0` trong `dgpo` dù rollout dùng `cfg=5.0`). Điều này tạo ra sự lệch giữa hàm mục tiêu đại diện (velocity matching) và phần thưởng đầu ra sau $K$ bước tích phân phi tuyến.
- **ReCT-Flow giải quyết:** Định nghĩa hành động tại bước $k$ là chính trạng thái kế tiếp $a_k = F_k(x_k; \theta, c)$ (dưới đúng `cfg_scale` và $\Delta\sigma_k$ của suy luận), và truyền ngược Vector-Jacobian Product (VJP) qua chính $F_k$ với trọng số lấy mẫu bước $1/\pi(k)$ (Định lý 5), khôi phục chính xác tổng đạo hàm quỹ đạo của phần thưởng terminal.

### Gap 2: Lệch Phân phối Off-Policy & Phụ thuộc Dữ liệu Cặp Tĩnh (Off-Policy Distribution Shift)
- **Các baseline mắc phải:** `flow_dpo`, `linear_dpo`, `pfm`, `pc_diffusion`, `alignflow` (học trên tập cặp tĩnh Pick-a-Pic do mô hình khác sinh), và `pnapo` (sinh cặp từ $\pi_{\text{ref}}$ ban đầu, trở thành off-policy khi $\theta$ dịch chuyển).
- **Bản chất Gap:** Trạng thái trung gian $x_\sigma$ được nội suy từ ảnh của các mô hình ngoài không nằm trên đa tạp quỹ đạo mà chính sách hiện tại $\pi_\theta$ thực sự đi qua khi suy luận.
- **ReCT-Flow giải quyết:** Hoàn toàn **on-policy** — ở mỗi iteration, tiền tố $x_0 \to x_k$ được tích phân trực tiếp bằng chính $\pi_\theta$ hiện hành.

### Gap 3: Phá vỡ Quỹ đạo ODE Tất định sang SDE (ODE–SDE Trajectory Mismatch & High Policy-Gradient Variance)
- **Các baseline mắc phải:** `flow_grpo` (Nhóm II), `fk_flow` (Nhóm III).
- **Bản chất Gap:** Để tính được $\log \pi_\theta(x_{k+1} \mid x_k)$ cho PPO hoặc tách hạt cho SMC, các phương pháp này buộc phải chuyển Flow ODE thành SDE bằng cách bơm nhiễu khuếch tán $g(\sigma)\,dW_\sigma$. Điều này làm thay đổi động lực học quỹ đạo so với suy luận ODE chuẩn của SD3.5, nhạy cảm với hệ số nhiễu và gây phương sai lớn cho ước lượng REINFORCE/PPO (đòi hỏi nhóm $G$ lớn và replay nhiều bước).
- **ReCT-Flow giải quyết:** Giữ nguyên **100% Flow ODE tất định** ở cả tiền tố lẫn hậu tố. Không cần hàm mật độ $\log \pi_\theta$ vì ReCT-Flow ước lượng trực tiếp đạo hàm không gian hành động $\nabla_{a_k} Q_k(a_k)$ bằng sai phân đối xứng đẳng hướng (antithetic finite difference).

### Gap 4: Phụ thuộc Reward Khả vi, Chi phí VRAM $\mathcal{O}(K)$ hoặc Overhead Suy luận (Differentiability, Memory & Inference Overhead)
- **Các baseline mắc phải:**
  - *Đòi hỏi $\nabla_x R$ khả vi:* `flowchef`, `ogfm` ($g^{\text{cov-A}}, g^{\text{cov-G}}$), `fmrg` (FMRG-J/E), `mfm` (MFM-G, MFM-FT). Bất lực trước các reward rời rạc / hộp đen (OCR, đếm vật thể, trình kiểm chứng logic, VLM API, điểm người dùng).
  - *Đòi hỏi backprop qua mạng vận tốc / Flow Map lúc tối ưu hoặc tốn thời gian chưng cất trước:* `ogfm` ($g^{\text{cov-G}}$), `fmrg`, `mfm`.
  - *Phát sinh chi phí hoặc độ trễ lúc suy luận (Test-time Overhead):* Toàn bộ Nhóm III (`flowchef`, `ogfm`, `fk_flow`, `steering_field`), Nhóm IV (`pfm`, `pc_diffusion`), và `fmrg` đều cần thêm NFE, nhiều hạt song song, mạng phụ trợ hoặc chính reward model tại thời điểm sinh ảnh.
- **ReCT-Flow giải quyết:**
  - **Zeroth-order trên hành động:** Chỉ cần truy vấn giá trị vô hướng $R(\cdot, c)$ (hoạt động với mọi reward hộp đen).
  - **VRAM $\mathcal{O}(1)$:** Toàn bộ tiền tố, nhánh nhiễu động, lookahead, hậu tố, VAE và Reward chạy dưới `torch.no_grad()`; đồ thị autograd chỉ mở duy nhất cho **1 bước $F_k$**.
  - **Zero inference overhead:** Toàn bộ thay đổi nằm trong trọng số LoRA của MMDiT (gộp được vào trọng số gốc, độ trễ suy luận tăng thêm $= 0$).

### Gap 5: Sai lệch Lookahead 1-Bước ở Vùng Nhiễu Cao (Uncontrolled One-Step Lookahead Bias)
- **Các baseline mắc phải:** `flowchef`, `fk_flow`, `ogfm` ($g^{\text{cov-A}}, g^{\text{sim-MC}}$), `fmrg` (terminal jump), `mfm` (MFM-GF trên $\widehat{x}_0$).
- **Bản chất Gap:** Các phương pháp này dùng trực tiếp phép dự phóng 1 bước $\widehat{x}_{\text{data}} = x_\sigma - \sigma v_\theta$ để chấm reward hoặc tính thế năng ở mọi mức nhiễu $\sigma$. Thực tế trên SD3.5, ở $\sigma$ lớn, trường vận tốc chưa thẳng hoàn toàn khiến $\widehat{x}_{\text{data}}$ bị mờ và sai lệch hệ thống so với trạng thái kết thúc thực sự $x_K$ sau khi chạy hết phần đuôi quỹ đạo ($Q_k^{\text{short}}(a) \neq Q_k^{\text{full}}(a)$).
- **ReCT-Flow giải quyết:** Tận dụng $G_L$ (từ $Q_k^{\text{short}}$) làm **biến kiểm soát (control variate)** rẻ tiền, đồng thời hiệu chỉnh bằng **phần dư Bernoulli–IPW**: $G_{\text{ReCT}} = G_L + \frac{B}{p}(G_H - G_L)$. Nhờ đó **triệt tiêu hoàn toàn lookahead bias** ($\mathbb{E}_B[G_{\text{ReCT}} \mid G_L, G_H] = G_H$) trong khi tiết kiệm $(1-p)$ (mặc định $75\%$) chi phí suffix rollout.

### Gap 6: Dẫn hướng Không theo Hàm Phần thưởng Mục tiêu (Reward-Agnostic / Static-Concept Steering)
- **Các baseline mắc phải:** `steering_field` (chỉ kéo/đẩy theo prompt cố định), `alignflow` (chỉ làm thẳng đường đi tới tập ảnh $x_w$ sẵn có).
- **Bản chất Gap:** Không tối ưu hoá trực tiếp theo một hàm đánh giá chất lượng hay sở thích $R(\mathcal{I}, c)$ cho trước.
- **ReCT-Flow giải quyết:** Tối ưu trực tiếp trên bất kỳ hàm reward mục tiêu $R(\mathcal{I}, c)$ nào.

### Bảng Tổng hợp Ma trận Gap (15 Baselines vs. ReCT-Flow)

| Baseline | Nhóm Lý thuyết | Gap 1: Đứt gãy Credit-Assignment | Gap 2: Off-Policy / Cặp tĩnh | Gap 3: Phá vỡ ODE $\to$ SDE | Gap 4a: Cần Reward khả vi | Gap 4b: Overhead lúc Suy luận | Gap 5: Lookahead Bias |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `flow_dpo` | I (Velocity DPO) | ✗ | ✗ | ✓ | ✓ (cặp tĩnh) | ✓ (0) | N/A |
| `linear_dpo` | I (Velocity DPO) | ✗ | ✗ | ✓ | ✓ (cặp tĩnh) | ✓ (0) | N/A |
| `pnapo` | I (Velocity DPO) | ✗ | ✗ ($\pi_{\text{ref}}$) | ✓ | ✓ | ✓ (0) | N/A |
| `dgpo` | I (Velocity DPO) | ✗ (CFG/step) | ✓ (On-policy) | ✓ | ✓ | ✓ (0) | N/A |
| `flow_grpo` | II (Stochastic RL) | △ (SDE proxy) | ✓ (On-policy) | ✗ | ✓ | ✓ (0) | ✓ (Full rollout) |
| `flowchef` | III (Test-Time) | △ (No train) | N/A | ✓ | ✗ | ✗ (Reward + $\nabla$) | ✗ |
| `ogfm` | III (Test-Time) | △ (No train) | N/A | ✓ | ✗ (trừ `sim-MC`) | ✗ (Reward/MC) | ✗ |
| `fk_flow` | III (Test-Time) | △ (No train) | N/A | ✗ | ✓ | ✗ ($M$ hạt + $R$) | ✗ |
| `steering_field` | III (Test-Time) | ✗ (Reward-agnostic) | N/A | ✓ | ✓ | ✗ (3x NFE) | N/A |
| `pfm` | IV (Aux Field) | ✗ | ✗ | ✓ | ✓ (cặp tĩnh) | ✗ (Aux ODE) | N/A |
| `pc_diffusion` | IV (Aux Cls) | ✗ | ✗ | ✓ | ✓ (cặp tĩnh) | ✗ (Cls $\nabla$) | N/A |
| `alignflow` | V (SDOT) | ✗ | ✗ | ✓ | ✓ (cặp tĩnh) | ✓ (0) | N/A |
| `fmrg` | V (Flow Map) | △ (Distill) | N/A | ✓ | ✗ | ✗ (Distill + $R$) | ✗ |
| `mfm` | V (Meta Flow) | △ (GLASS/Doob) | △ (MFM-FT) | ✓ | ✗ (trừ `MFM-GF`) | ✗ (nếu steering) | ✗ (`MFM-GF`) |
| **ReCT-Flow** | **Control-Variate Policy Opt** | **✓ (Exact $F_k$ VJP)** | **✓ (On-policy)** | **✓ (Exact ODE)** | **✓ (Black-box)** | **✓ (0)** | **✓ (Bernoulli–IPW)** |

*(Ký hiệu: **✓** = Đạt yêu cầu / Không mắc Gap; **✗** = Mắc Gap; **△** = Giải quyết một phần hoặc gián tiếp.)*

---

## 4. Phần III: Dẫn xuất, Formulation & Hệ thống Chứng minh Toán học của ReCT-Flow

### 4.1. Dẫn xuất từ Motivation đến Kiến trúc Estimator

Xét mục tiêu $J(\theta) = \mathbb{E}_{c, x_0}[R(\mathcal{D}(x_K(\theta; x_0, c)), c)]$. Để tránh cả hai cực đoan là (a) unroll $K$ bước tốn VRAM $\mathcal{O}(K)$ và đòi hỏi $R$ khả vi, và (b) bơm nhiễu SDE gây mismatch, ta dẫn xuất bộ ước lượng ReCT-Flow theo 4 bước liên hoàn:

1. **Bước 1 — Phân rã quỹ đạo theo hành động bước $k$:**  
   Cố định $(x_0, c)$, quỹ đạo tất định $x_{k+1} = F_k(x_k; \theta, c)$ cho phép định nghĩa **hàm giá trị hành động toàn phần (Full-Rollout Value)** tại bước $k$:
   $$
   Q_k^{\text{full}}(a) \triangleq R\Big( \mathcal{D}\big(\Phi_{k+1 \to K}(a; \theta, c)\big), \, c \Big), \qquad \Phi_{k+1 \to K}(a; \theta, c) \triangleq (F_{K-1} \circ \dots \circ F_{k+1})(a),
   $$
   với quy ước $\Phi_{K \to K}(a) = a$. Theo quy tắc dây chuyền (Định lý 5), đạo hàm toàn phần $\nabla_\theta R(\mathcal{D}(x_K))$ tách thành tổng $\sum_{k=0}^{K-1} (\frac{\partial F_k}{\partial \theta})^\top \nabla_{a_k} Q_k^{\text{full}}(a_k)$, cho phép **chỉ giữ đồ thị autograd tại duy nhất bước $k$** khi lấy mẫu $k \sim \pi$ với trọng số $1/\pi(k)$.

2. **Bước 2 — Làm trơn Gaussian & Sai phân Đối xứng (Zero-Order Action Gradient):**  
   Để không cần $R$ khả vi, thay $Q_k^{\text{full}}$ bằng phiên bản làm trơn Gaussian bán kính $\delta > 0$:
   $$
   Q_{k, \delta}^{\text{full}}(a) \triangleq \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)}\big[ Q_k^{\text{full}}(a + \delta \epsilon) \big].
   $$
   Nhờ Bổ đề Stein đối xứng (Định lý 2), với $\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)$ và hai nhánh đối xứng $a_k^{(\pm)} = \operatorname{sg}(a_k) \pm \delta \epsilon$, bộ ước lượng:
   $$
   G_H \triangleq \frac{Q_k^{\text{full}}(a_k^{(+)}) - Q_k^{\text{full}}(a_k^{(-)})}{2\delta} \, \epsilon
   $$
   là ước lượng không chệch chính xác của $\nabla_{a_k} Q_{k,\delta}^{\text{full}}(a_k)$.

3. **Bước 3 — Biến kiểm soát Lookahead & Hiệu chỉnh Phần dư Bernoulli–IPW:**  
   Tính $G_H$ đòi hỏi tích phân hết phần hậu tố $(K - k - 1)$ bước cho cả hai nhánh $(+)$ và $(-)$. Tận dụng hình học đường thẳng của Flow Matching, ta định nghĩa **hàm giá trị proxy ngắn hạn (Short Lookahead Value)** chỉ tốn $1$ lần gọi MMDiT mỗi nhánh:
   $$
   \widehat{x}_{\text{data}}(a, \sigma_{k+1}) \triangleq \begin{cases} a - \sigma_{k+1} \, v_\theta^{\text{cfg}}(a, \sigma_{k+1}, c), & k + 1 < K, \\ a, & k + 1 = K, \end{cases} \qquad
   Q_k^{\text{short}}(a) \triangleq R\Big( \mathcal{D}\big(\widehat{x}_{\text{data}}(a, \sigma_{k+1})\big), \, c \Big),
   $$
   và bộ ước lượng sai phân đối xứng tương ứng trên **cùng hướng $\epsilon$** (Common Random Numbers):
   $$
   G_L \triangleq \frac{Q_k^{\text{short}}(a_k^{(+)}) - Q_k^{\text{short}}(a_k^{(-)})}{2\delta} \, \epsilon.
   $$
   Lấy mẫu độc lập $B \sim \operatorname{Bernoulli}(p)$ với $p \in (0, 1]$, bộ ước lượng **ReCT-Flow** là:
   $$
   G_{\text{ReCT}} \triangleq G_L + \frac{B}{p} \big( G_H - G_L \big).
   $$

4. **Bước 4 — Hàm mất mát VJP qua Bước chuyển Solver:**  
   Với chỉ số $k \sim \pi$ ($\pi(k) > 0$, mặc định $\pi(k) = 1/K$), hàm mất mát đại diện của ReCT-Flow là:
   $$
   \mathcal{L}_{\text{policy}}(\theta) \triangleq -\frac{1}{\pi(k)} \left\langle F_k\big(\operatorname{sg}(x_k); \theta, c\big), \, \operatorname{sg}\big(G_{\text{ReCT}}\big) \right\rangle_F.
   $$

---

### 4.2. Hệ thống Định lý & Chứng minh Đầy đủ

#### Định lý 1 (Đẳng thức Dự phóng Tuyến tính Chính xác & Điều kiện Phát sinh Lookahead Bias)

> **Phát biểu:**
> 1. Với mọi $\sigma \in [0, 1]$ và $(x_{\text{data}}, x_{\text{noise}})$, nếu trường vận tốc đạt giá trị tuyến tính lý tưởng $v^*(x_\sigma, \sigma) = x_{\text{noise}} - x_{\text{data}}$ dọc đường nội suy $x_\sigma = (1 - \sigma) x_{\text{data}} + \sigma x_{\text{noise}}$, thì:
>    $$
>    \widehat{x}_{\text{data}}(x_\sigma, v^*) = x_\sigma - \sigma v^*(x_\sigma, \sigma) = x_{\text{data}}, \qquad \forall \sigma \in [0, 1].
>    $$
> 2. Ngược lại, với trường vận tốc thực tế $v_\theta(x_\sigma, \sigma) = \mathbb{E}[x_{\text{noise}} - x_{\text{data}} \mid x_\sigma] + e_\theta(x_\sigma, \sigma)$ có sai số quỹ đạo cong, sai số dự phóng tại mức nhiễu $\sigma$ tỷ lệ tuyến tính với $\sigma$:
>    $$
>    \widehat{x}_{\text{data}}(x_\sigma, v_\theta) - x_K = \sigma \big( v^*(x_\sigma, \sigma) - v_\theta(x_\sigma, \sigma) \big) + \mathcal{O}(\text{sai số tích phân}),
>    $$
>    giải thích tại sao $Q_k^{\text{short}}$ phát sinh bias lớn ở vùng $\sigma$ cao nhưng tương quan chặt với $Q_k^{\text{full}}$ khi $\sigma$ nhỏ hoặc quỹ đạo gần thẳng.

**Chứng minh:**  
1. Thay trực tiếp $x_\sigma = (1 - \sigma)x_{\text{data}} + \sigma x_{\text{noise}}$ và $v^* = x_{\text{noise}} - x_{\text{data}}$:
   $$
   \widehat{x}_{\text{data}}(x_\sigma, v^*) = \big[(1 - \sigma)x_{\text{data}} + \sigma x_{\text{noise}}\big] - \sigma \big[x_{\text{noise}} - x_{\text{data}}\big] = (1 - \sigma + \sigma)x_{\text{data}} = x_{\text{data}}.
   $$
2. Với trường vận tốc thực tế, $x_\sigma - \sigma v_\theta(x_\sigma, \sigma) = x_{\text{data}} + \sigma(v^*(x_\sigma, \sigma) - v_\theta(x_\sigma, \sigma))$. Khi $v_\theta$ chưa thẳng hoàn toàn tại $\sigma \approx 1$, hệ số nhân $\sigma$ khuếch đại độ lệch vận tốc thành độ mờ/sai lệch cấu trúc trên $\widehat{x}_{\text{data}}$, dẫn đến $Q_k^{\text{short}}(a) \neq Q_k^{\text{full}}(a)$. $\blacksquare$

---

#### Định lý 2 (Bổ đề Stein Đối xứng, Tính Không chệch đối với $Q_\delta$ & Chặn Sai số $\mathcal{O}(\delta^2)$)

Với bất kỳ hàm khả tích Borel $Q : \mathbb{R}^D \to \mathbb{R}$ tăng trưởng đa thức và $\delta > 0$, xét $Q_\delta(a) = \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)}[Q(a + \delta\epsilon)]$.

> **Phát biểu:**
> 1. *(Tính khả vi và Không chệch của Sai phân Đối xứng):* Ngay cả khi $Q$ **không khả vi**, $Q_\delta \in C^\infty(\mathbb{R}^D)$ và với $\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)$:
>    $$
>    \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)} \left[ \frac{Q(a + \delta\epsilon) - Q(a - \delta\epsilon)}{2\delta} \, \epsilon \right] = \nabla_a Q_\delta(a).
>    $$
> 2. *(Chặn sai số làm trơn bậc $\mathcal{O}(\delta^2)$):* Nếu $Q \in C^2(\mathbb{R}^D)$ có Hessian $L_H$-Lipschitz ($\|\nabla^2 Q(y) - \nabla^2 Q(a)\|_{\text{op}} \le L_H \|y - a\|_2$), thì:
>    $$
>    \big\| \nabla_a Q_\delta(a) - \nabla_a Q(a) \big\|_2 \le \frac{L_H \, \delta^2 D}{2}.
>    $$
>    Đặc biệt, với mọi hàm bậc hai, sai số làm trơn bằng $0$ với mọi $\delta > 0$.

**Chứng minh:**
1. Đổi biến $y = a + \delta u$ ($dy = \delta^D du$) với mật độ chuẩn $\phi(u) = (2\pi)^{-D/2} e^{-\frac{1}{2}\|u\|_2^2}$:
   $$
   Q_\delta(a) = \frac{1}{(2\pi\delta^2)^{D/2}} \int_{\mathbb{R}^D} Q(y) \exp\!\left(-\frac{\|y - a\|_2^2}{2\delta^2}\right) dy.
   $$
   Nhờ tính suy giảm hàm mũ của nhân Gaussian và tăng trưởng đa thức của $Q$, ta được phép lấy đạo hàm dưới dấu tích phân (chứng tỏ $Q_\delta \in C^\infty$):
   $$
   \nabla_a Q_\delta(a) = \int_{\mathbb{R}^D} Q(a + \delta u) \frac{u}{\delta} \phi(u) \, du = \mathbb{E}_\epsilon \left[ \frac{Q(a + \delta\epsilon)}{\delta} \epsilon \right].
   $$
   Do $\epsilon \stackrel{d}{=} -\epsilon$, thay $\epsilon \mapsto -\epsilon$ cho $\nabla_a Q_\delta(a) = \mathbb{E}_\epsilon \left[ -\frac{Q(a - \delta\epsilon)}{\delta} \epsilon \right]$. Cộng hai đẳng thức và chia đôi thu được kết quả.
2. Với $Q$ có Hessian $L_H$-Lipschitz, theo khai triển Taylor:
   $$
   \nabla Q(a + \delta\epsilon) - \nabla Q(a) - \delta \nabla^2 Q(a)\epsilon = \int_0^1 \big(\nabla^2 Q(a + t\delta\epsilon) - \nabla^2 Q(a)\big)\delta\epsilon \, dt,
   $$
   suy ra $\|\nabla Q(a + \delta\epsilon) - \nabla Q(a) - \delta \nabla^2 Q(a)\epsilon\|_2 \le \int_0^1 L_H t \delta^2 \|\epsilon\|_2^2 \, dt = \frac{L_H \delta^2}{2}\|\epsilon\|_2^2$. Vì $\mathbb{E}[\nabla^2 Q(a)\epsilon] = 0$ và $\nabla Q_\delta(a) = \mathbb{E}[\nabla Q(a + \delta\epsilon)]$, áp dụng bất đẳng thức Jensen:
   $$
   \|\nabla Q_\delta(a) - \nabla Q(a)\|_2 \le \mathbb{E}\big[\|\nabla Q(a + \delta\epsilon) - \nabla Q(a) - \delta \nabla^2 Q(a)\epsilon\|_2\big] \le \frac{L_H \delta^2}{2} \mathbb{E}[\|\epsilon\|_2^2] = \frac{L_H \delta^2 D}{2}. \qquad \blacksquare
   $$

---

#### Định lý 3 (Tính Không chệch có Điều kiện & Toàn phần của Hiệu chỉnh Bernoulli–IPW)

> **Phát biểu:** Cho $p \in (0, 1]$ và $B \sim \operatorname{Bernoulli}(p)$ độc lập với $(c, x_0, k, \epsilon)$. Khi đó:
> 1. $\mathbb{E}_B\big[ G_{\text{ReCT}} \mid G_L, G_H \big] = G_H$.
> 2. $\mathbb{E}_{B, \epsilon}\big[ G_{\text{ReCT}} \mid x_k, c \big] = \nabla_{a_k} Q_{k, \delta}^{\text{full}}(a_k)$.

**Chứng minh:**
1. Vì $B \perp\!\!\!\perp (G_L, G_H)$ và $\mathbb{E}_B[B] = p$:
   $$
   \mathbb{E}_B\big[ G_{\text{ReCT}} \mid G_L, G_H \big] = G_L + \frac{\mathbb{E}_B[B]}{p} (G_H - G_L) = G_L + (G_H - G_L) = G_H.
   $$
2. Áp dụng luật kỳ vọng lặp (Law of Iterated Expectations) và Định lý 2 cho $Q = Q_k^{\text{full}}$:
   $$
   \mathbb{E}_{B, \epsilon}\big[ G_{\text{ReCT}} \mid x_k, c \big] = \mathbb{E}_\epsilon\Big[ \mathbb{E}_B\big[ G_{\text{ReCT}} \mid G_L, G_H \big] \,\Big|\, x_k, c \Big] = \mathbb{E}_\epsilon\big[ G_H \mid x_k, c \big] = \nabla_{a_k} Q_{k, \delta}^{\text{full}}(a_k). \qquad \blacksquare
   $$

---

#### Định lý 4 (Phân rã Phương sai Tổng, Điều kiện Giảm Phương sai & Xác suất Hiệu chỉnh Tối ưu $p^*$)

Đặt $\mathcal{V}(G) \triangleq \operatorname{Tr}(\operatorname{Cov}(G)) = \mathbb{E}[\|G - \mathbb{E}[G]\|_2^2]$ và $\Delta_{\text{res}} \triangleq \mathbb{E}_\epsilon[\|G_H - G_L\|_2^2]$.

> **Phát biểu:**
> 1. *(Phân rã phương sai chính xác):* Cố định $(x_k, c)$:
>    $$
>    \mathcal{V}(G_{\text{ReCT}}) = \mathcal{V}(G_H) + \frac{1 - p}{p} \, \Delta_{\text{res}}.
>    $$
> 2. *(Tối ưu hoá Chi phí × Phương sai):* Gọi $c_0 > 0$ là chi phí cố định mỗi bước (prefix + 2 nhánh lookahead + 1 VJP) và $c_{\text{full}} > 0$ là chi phí bổ sung của 2 nhánh suffix rollout. Với chi phí kỳ vọng $C(p) = c_0 + p \, c_{\text{full}}$, tích $\Psi(p) = C(p) \cdot \mathcal{V}(G_{\text{ReCT}})$ đạt cực tiểu duy nhất trên $(0, 1]$ tại:
>    $$
>    p^* = \min\!\left( 1, \; \sqrt{ \frac{c_0 \, \Delta_{\text{res}}}{c_{\text{full}} \cdot \max\big(\mathcal{V}(G_H) - \Delta_{\text{res}}, \, 0\big)} } \right).
>    $$
>    ReCT-Flow ($p < 1$) cho phương sai thấp hơn Full-Rollout FD ($p = 1$) ở cùng ngân sách tính toán khi và chỉ khi:
>    $$
>    \frac{\Delta_{\text{res}}}{\mathcal{V}(G_H)} < \frac{c_{\text{full}}}{c_0 + c_{\text{full}}}.
>    $$

**Chứng minh:**
1. Gọi $\mathcal{F} = \sigma(G_L, G_H)$. Theo Luật Phương sai Toàn phần:
   $$
   \operatorname{Cov}(G_{\text{ReCT}}) = \operatorname{Cov}_\epsilon\big(\mathbb{E}_B[G_{\text{ReCT}} \mid \mathcal{F}]\big) + \mathbb{E}_\epsilon\big[\operatorname{Cov}_B(G_{\text{ReCT}} \mid \mathcal{F})\big].
   $$
   Từ Định lý 3, $\mathbb{E}_B[G_{\text{ReCT}} \mid \mathcal{F}] = G_H$. Với số hạng thứ hai, $\operatorname{Var}(B) = p(1 - p)$ nên:
   $$
   \operatorname{Cov}_B(G_{\text{ReCT}} \mid \mathcal{F}) = \frac{p(1 - p)}{p^2} (G_H - G_L)(G_H - G_L)^\top = \frac{1 - p}{p}(G_H - G_L)(G_H - G_L)^\top.
   $$
   Lấy vết (trace) hai vế và kỳ vọng theo $\epsilon$ thu được $\mathcal{V}(G_{\text{ReCT}}) = \mathcal{V}(G_H) + \frac{1-p}{p}\Delta_{\text{res}}$.
2. Đặt $V_0 \triangleq \mathcal{V}(G_H) - \Delta_{\text{res}}$. Ta có $\mathcal{V}(G_{\text{ReCT}}) = V_0 + \frac{\Delta_{\text{res}}}{p}$, nên:
   $$
   \Psi(p) = c_0 V_0 + c_{\text{full}}\Delta_{\text{res}} + p \, c_{\text{full}} V_0 + \frac{c_0 \Delta_{\text{res}}}{p}.
   $$
   Khi $V_0 > 0$, $\Psi(p)$ lồi chặt trên $(0, \infty)$; giải $\Psi'(p) = c_{\text{full}} V_0 - \frac{c_0 \Delta_{\text{res}}}{p^2} = 0$ và chiếu lên $(0, 1]$ cho $p^*$. Điều kiện $p^* < 1 \iff c_0 \Delta_{\text{res}} < c_{\text{full}}(\mathcal{V}(G_H) - \Delta_{\text{res}}) \iff \frac{\Delta_{\text{res}}}{\mathcal{V}(G_H)} < \frac{c_{\text{full}}}{c_0 + c_{\text{full}}}$. $\blacksquare$

---

#### Định lý 5 (Phân rã Đạo hàm Toàn phần Quỹ đạo, Tính Không chệch của $1/\pi(k)$ & Tính Đúng dấu Tự động)

> **Phát biểu:**
> 1. *(Exact Trajectory Chain Rule):* Với quỹ đạo $x_{k+1} = F_k(x_k; \theta, c)$ và $R$ khả vi:
>    $$
>    \nabla_\theta R\big(\mathcal{D}(x_K(\theta)), c\big) = \sum_{k=0}^{K-1} \left( \frac{\partial F_k(x_k; \theta, c)}{\partial \theta} \right)^\top \nabla_{a_k} Q_k^{\text{full}}(a_k)\Big|_{a_k = x_{k+1}}.
>    $$
> 2. *(Tính không chệch của $\mathcal{L}_{\text{policy}}$ với $k \sim \pi$):* Với $\pi(k) > 0$ ($\sum_{k=0}^{K-1}\pi(k) = 1$) độc lập với $(B, \epsilon)$:
>    $$
>    \mathbb{E}_{k \sim \pi, B, \epsilon}\Big[ -\nabla_\theta \mathcal{L}_{\text{policy}}(\theta) \,\Big|\, x_0, c \Big] = \sum_{k=0}^{K-1} \left( \frac{\partial F_k(x_k; \theta, c)}{\partial \theta} \right)^\top \nabla_{a_k} Q_{k, \delta}^{\text{full}}(a_k).
>    $$
> 3. *(Tính đúng dấu tự động dưới Reverse-$\sigma$):* Một bước gradient descent $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}_{\text{policy}}(\theta)$ dịch chuyển trạng thái $a_k$ theo chiều dương của $G_{\text{ReCT}}$ ($\langle \Delta a_k, G_{\text{ReCT}} \rangle \ge 0$, chặt $> 0$ nếu $G_{\text{ReCT}} \notin \ker((\partial F_k/\partial\theta)^\top)$).

**Chứng minh:**
1. Đặt $J_j = \frac{\partial F_j}{\partial x_j}$ và $B_k = \frac{\partial F_k(x_k; \theta, c)}{\partial \theta}$ (đạo hàm riêng trực tiếp tại bước $k$). Bằng quy nạp ngược dọc chuỗi hợp thành:
   $$
   \frac{d x_K}{d\theta} = \sum_{k=0}^{K-1} \left( \prod_{j=K-1}^{k+1} J_j \right) B_k = \sum_{k=0}^{K-1} \frac{\partial \Phi_{k+1 \to K}(x_{k+1})}{\partial x_{k+1}} \cdot \frac{\partial F_k(x_k; \theta, c)}{\partial \theta}.
   $$
   Nhân chuyển vị vào $\nabla_{x_K} R(\mathcal{D}(x_K), c)$ và nhận ra $(\frac{\partial \Phi_{k+1\to K}}{\partial a_k})^\top \nabla_{x_K} R = \nabla_{a_k} Q_k^{\text{full}}(a_k)$ cho ra đẳng thức (1).
2. Từ $\mathcal{L}_{\text{policy}}(\theta) = -\frac{1}{\pi(k)} \langle F_k(\operatorname{sg}(x_k); \theta, c), \operatorname{sg}(G_{\text{ReCT}}) \rangle_F$, suy ra $-\nabla_\theta \mathcal{L}_{\text{policy}}(\theta) = \frac{1}{\pi(k)} (\frac{\partial F_k}{\partial \theta})^\top G_{\text{ReCT}}$. Lấy kỳ vọng theo $(B, \epsilon)$ (Định lý 3) rồi theo $k \sim \pi$:
   $$
   \mathbb{E}_{k, B, \epsilon}[-\nabla_\theta \mathcal{L}_{\text{policy}}(\theta) \mid x_0, c] = \sum_{k=0}^{K-1} \pi(k) \cdot \frac{1}{\pi(k)} \left(\frac{\partial F_k}{\partial \theta}\right)^\top \nabla_{a_k} Q_{k,\delta}^{\text{full}}(a_k).
   $$
3. Với $\Delta\theta = -\eta \nabla_\theta \mathcal{L}_{\text{policy}}(\theta) = \frac{\eta}{\pi(k)}(\frac{\partial F_k}{\partial \theta})^\top G_{\text{ReCT}}$, biến thiên bậc nhất của $a_k$ là:
   $$
   \Delta a_k = \frac{\partial F_k}{\partial \theta}\Delta\theta + \mathcal{O}(\eta^2) = \frac{\eta}{\pi(k)} \left(\frac{\partial F_k}{\partial \theta}\right)\left(\frac{\partial F_k}{\partial \theta}\right)^\top G_{\text{ReCT}} + \mathcal{O}(\eta^2),
   $$
   do đó $\langle \Delta a_k, G_{\text{ReCT}} \rangle = \frac{\eta}{\pi(k)} \big\|(\frac{\partial F_k}{\partial \theta})^\top G_{\text{ReCT}}\big\|_2^2 + \mathcal{O}(\eta^2) \ge 0$. Dưới reverse-$\sigma$, vì $\frac{\partial F_k}{\partial \theta} = -|\Delta\sigma_k|\frac{\partial v_\theta^{\text{cfg}}}{\partial \theta}$, dấu âm của $\Delta\sigma_k$ tự động được hấp thụ vào Jacobian để $a_k$ tiến theo chiều tăng reward. $\blacksquare$

---

#### Mệnh đề 6 (Độ phức tạp Bộ nhớ $\mathcal{O}(1)$ & Kỳ vọng Số lần gọi Mô hình NFE)

> **Phát biểu:** Với số bước rollout $K$ và xác suất hiệu chỉnh $p \in (0, 1]$ dưới phân phối đều $\pi(k) = 1/K$:
> 1. **Đỉnh bộ nhớ kích hoạt (Peak Activation VRAM):** Độc lập với $K$, ở mức $\mathcal{O}(1)$ tương đương đúng **1 lần lan truyền ngược qua 1 bước MMDiT** (không giữ đồ thị của $(K-1)$ bước còn lại, VAE hay Reward Model).
> 2. **Kỳ vọng số lần đánh giá trường vận tốc (Expected Forward NFE per iteration):**
>    - Tiền tố + tâm hành động ($0 \to k+1$): $\mathbb{E}[k + 1] = \frac{K+1}{2}$.
>    - Hai nhánh lookahead $G_L$: $2 \cdot \mathbb{P}(k < K-1) = 2\left(1 - \frac{1}{K}\right)$.
>    - Hai nhánh hậu tố $G_H$ (chỉ chạy với xác suất $p$): $2p \cdot \mathbb{E}[K - 1 - k] = p(K - 1)$.
>    - Bước VJP có gradient: $1$ lần forward + $1$ lần backward.
>    Tổng kỳ vọng forward NFE là $\frac{K + 5}{2} - \frac{2}{K} + p(K - 1)$ (chú ý mỗi lần gọi `SD35DenoiserWrapper` có CFG thực hiện 2 pass `cond`/`uncond`). Khi $K = 8, p = 0.25$, trung bình chỉ tốn $8.0$ lần gọi `wrapper` forward (so với $13.25$ nếu $p = 1$, giảm $\approx 40\%$ chi phí forward và giảm $75\%$ số lần gọi VAE + Reward cho nhánh hậu tố).

---

## 5. Thuật toán Hoàn chỉnh & Đối chiếu Mã nguồn

### 5.1. Mã giả Chuẩn (Algorithm: ReCT-Flow Training Loop)

```text
Đầu vào: MMDiT đóng băng + LoRA tham số θ, VAE D, Reward R,
         lưới nhiễu 1 = σ_0 > σ_1 > ... > σ_K = 0, bán kính δ > 0,
         xác suất hiệu chỉnh p ∈ (0, 1], tốc độ học η, max_grad_norm.

Cho t = 1, ..., T:
  1. Lấy mẫu prompt c, nhiễu khởi đầu x_0 ~ N(0, I_D), và bước k ~ Uniform{0, ..., K-1}.
  2. [no_grad] Chạy tiền tố ODE:
        x_k ← (F_{k-1} ∘ ... ∘ F_0)(x_0; θ, c)
        a_k ← F_k(x_k; θ, c)
  3. Lấy mẫu hướng nhiễu ε ~ N(0, I_D); tạo hai nhánh đối xứng:
        a_k^(+) ← a_k + δ ε,    a_k^(-) ← a_k - δ ε
  4. [no_grad] Đánh giá proxy lookahead 1 bước trên cả hai nhánh:
        r_short^(±) ← R(D(Lookahead(a_k^(±), σ_{k+1})), c)
        G_L ← ((r_short^(+) - r_short^(-)) / (2δ)) · ε
  5. Lấy mẫu độc lập B ~ Bernoulli(p):
        Nếu B = 1:
          [no_grad] Chạy hậu tố ODE đầy đủ (k+1 → K) cho cả hai nhánh:
            r_full^(±) ← R(D(Φ_{k+1→K}(a_k^(±))), c)
            G_H ← ((r_full^(+) - r_full^(-)) / (2δ)) · ε
          G_ReCT ← G_L + (1/p) · (G_H - G_L)
        Ngược lại (B = 0):
          G_ReCT ← G_L
  6. [with_grad] Tính lại duy nhất 1 bước chuyển có đồ thị autograd:
        â_k ← F_k(sg(x_k); θ, c)
        L_policy(θ) ← -K · ⟨â_k, sg(G_ReCT)⟩_F
  7. Lan truyền ngược ∇_θ L_policy(θ), cắt chuẩn gradient LoRA (max_norm),
     cập nhật θ bằng AdamW.
```

### 5.2. Bảng Đối chiếu 1–1 với Mã nguồn

| Ký hiệu Toán học | Thành phần trong [rect_flow.py](file:///Users/hieunguyen/flow_matching_alignment/experiment/baselines/rect_flow.py) | Ghi chú triển khai |
|---|---|---|
| $F_k(x_k; \theta, c)$ | `_transition(x, j, pred)` + `SD35DenoiserWrapper` | `dt = sigmas[j+1] - sigmas[j] < 0`, `cfg_scale = 5.0` |
| $\widehat{x}_{\text{data}}(a, \sigma_{k+1})$ | `_lookahead(x, k + 1, ctx)` | Trả nguyên $a$ nếu `k + 1 >= n_rollout` |
| $\Phi_{k+1 \to K}(a)$ | `_rollout(x, k + 1, n_rollout, ctx)` | Chạy hoàn toàn trong `torch.no_grad()` |
| $G_L, G_H, G_{\text{ReCT}}$ | `estimate_action_gradient(...) -> RectEstimate` | `delta = 0.05`, `p_full = 0.25` |
| $\mathcal{L}_{\text{policy}}(\theta)$ | `policy_loss(next_state, est.gradient, 1.0 / n_rollout)` | $\pi(k) = 1/K$ |
| Tham số hoá & Tối ưu | `inject_sd35_lora_adapters(...)` + `AdamW` | `clip_grad_norm_`, kiểm tra `torch.isfinite` |

---

## 6. Biên giới Lý thuyết & Lưu ý Triển khai

1. **Đạo hàm của Hàm Làm trơn $Q_\delta$:** Định lý 2 và 3 chứng minh $G_{\text{ReCT}}$ là ước lượng không chệch của $\nabla_{a_k} Q_{k,\delta}^{\text{full}}(a_k)$, không phải của $\nabla Q^{\text{full}}$ không làm trơn ở $\delta$ hữu hạn. Khi chọn $\delta$, cần cân bằng giữa sai số làm trơn $\mathcal{O}(\delta^2)$ và độ ổn định số học `float16`/`bfloat16` của MMDiT/VAE (mặc định $\delta = 0.05$).
2. **Điều kiện độc lập của $B$:** Tính không chệch $\mathbb{E}_B[G_{\text{ReCT}} \mid G_L, G_H] = G_H$ chỉ đúng khi $B \sim \operatorname{Bernoulli}(p)$ được lấy mẫu độc lập, không phụ thuộc vào giá trị của $G_L$.
3. **Phương sai theo chiều $D$ & Bộ tối ưu thực tế:** Sai phân hữu hạn một hướng $\epsilon \in \mathbb{R}^D$ có phương sai tỷ lệ với $D$. Control variate $G_L$, gradient clipping (`max_grad_norm = 1.0`) và chuẩn hoá bậc hai theo toạ độ của `AdamW` giúp ổn định quá trình hội tụ thực tế, dù `AdamW` và clipping làm thay đổi hướng cập nhật so với SGD lý thuyết thuần tuý.
