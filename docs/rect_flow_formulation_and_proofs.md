# ReCT-Flow: Nền Tảng Toán Học, Phân Tích Gap Baseline, Formulation & Chứng Minh Đầy Đủ

> **Phạm vi tài liệu:** Xây dựng đầy đủ động lực nghiên cứu (motivation), phân nhóm và phân tích khoảng trống (gap) của các phương pháp căn chỉnh (alignment) trước đây cho Flow Matching, giải thích cơ chế **ReCT-Flow** (*Residual-Corrected Terminal-Reward Flow*) bao phủ các gap này, kèm hệ thống công thức (formulation) và chứng minh toán học đầy đủ.  
> **Kiến trúc mục tiêu:** Stable Diffusion 3.5-Medium (MMDiT 2.5B tham số, 16 kênh latent, FlowMatch Euler ODE) — khớp trực tiếp với cài đặt tại `experiment/baselines/rect_flow.py`.

---

## Mục lục

1. [Nền tảng Toán học (Mathematical Foundations)](#1-nền-tảng-toán-học-mathematical-foundations)
2. [Phân nhóm các Baseline trước & Phân tích Gap](#2-phân-nhóm-các-baseline-trước--phân-tích-gap)
3. [Motivation & Cách ReCT-Flow bao phủ toàn bộ các Gap](#3-motivation--cách-rect-flow-bao-phủ-toàn-bộ-các-gap)
4. [Formulation chi tiết của ReCT-Flow](#4-formulation-chi-tiết-của-rect-flow)
5. [Hệ thống Định lý & Chứng minh Đầy đủ](#5-hệ-thống-định-lý--chứng-minh-đầy-đủ)
6. [Thuật toán & Đối chiếu Mã nguồn](#6-thuật-toán--đối-chiếu-mã-nguồn)
7. [Biên giới Lý thuyết & Lưu ý Thực nghiệm](#7-biên-giới-lý-thuyết--lưu-ý-thực-nghiệm)

---

## 1. Nền tảng Toán học (Mathematical Foundations)

### 1.1. Conditional Flow Matching & Quy ước Reverse-$\sigma$ của SD3.5-Medium

Xét không gian latent $\mathcal{X} = \mathbb{R}^D$ (với SD3.5-Medium ở độ phân giải $512 \times 512$, $D = 16 \times 64 \times 64 = 65{,}536$). Gọi $x_{\text{data}} \sim p_{\text{data}}$ là latent sạch của ảnh đã qua chuẩn hoá VAE và $x_{\text{noise}} \sim p_1 = \mathcal{N}(0, \mathbf{I}_D)$ là nhiễu Gaussian chuẩn.

Theo quy ước **reverse-$\sigma$** của `FlowMatchEulerDiscreteScheduler` (cài đặt tại `experiment/core/path.py`), đường nội suy tuyến tính nối dữ liệu sạch ($\sigma = 0$) và nhiễu thuần ($\sigma = 1$) được định nghĩa là:
$$
x_\sigma = (1 - \sigma) x_{\text{data}} + \sigma x_{\text{noise}}, \qquad \sigma \in [0, 1].
$$

Lấy đạo hàm theo $\sigma$ thu được **trường vận tốc mục tiêu (target velocity)**:
$$
u(x_\sigma \mid x_{\text{data}}, x_{\text{noise}}) = \frac{d x_\sigma}{d \sigma} = x_{\text{noise}} - x_{\text{data}}.
$$

Mô hình nền SD3.5-Medium học trường vận tốc tham số hoá $v_\theta(x_\sigma, \sigma, c)$ điều kiện theo ngữ cảnh văn bản $c$ (từ bộ 3 encoder CLIP-L + CLIP-G + T5-XXL) bằng mục tiêu Conditional Flow Matching (CFM):
$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{\sigma, x_{\text{data}}, x_{\text{noise}}, c} \left[ \left\| v_\theta(x_\sigma, \sigma, c) - (x_{\text{noise}} - x_{\text{data}}) \right\|_2^2 \right].
$$

### 1.2. Bộ giải ODE Rời rạc (Discrete Flow-Euler) & CFG trong Không gian Vận tốc

Cho lưới mức nhiễu giảm nghiêm ngặt $1 = \sigma_0 > \sigma_1 > \dots > \sigma_K = 0$ với bước nhảy âm nghiêm ngặt:
$$
\Delta \sigma_k = \sigma_{k+1} - \sigma_k < 0, \qquad k \in \{0, 1, \dots, K-1\}.
$$

Tại bước $k$, với Classifier-Free Guidance (CFG) tỷ lệ $s_{\text{cfg}} \ge 1$ (`experiment/core/solver.py`), vận tốc hiệu dụng là:
$$
v_\theta^{\text{cfg}}(x_k, \sigma_k, c) = v_\theta(x_k, \sigma_k, \emptyset) + s_{\text{cfg}} \Big( v_\theta(x_k, \sigma_k, c) - v_\theta(x_k, \sigma_k, \emptyset) \Big).
$$

Hàm chuyển trạng thái (solver transition) tất định $F_k : \mathbb{R}^D \times \Theta \to \mathbb{R}^D$ cập nhật latent theo phương pháp Euler tiến theo chiều giảm $\sigma$:
$$
x_{k+1} = F_k(x_k; \theta, c) \triangleq x_k + \Delta \sigma_k \, v_\theta^{\text{cfg}}(x_k, \sigma_k, c) = x_k - |\Delta \sigma_k| \, v_\theta^{\text{cfg}}(x_k, \sigma_k, c).
$$

Bắt đầu từ $x_0 \sim \mathcal{N}(0, \mathbf{I}_D)$, quá trình sinh ảnh là phép hợp thành tất định $K$ bước:
$$
x_K(\theta; x_0, c) = \left( F_{K-1}(\cdot; \theta, c) \circ \dots \circ F_0(\cdot; \theta, c) \right)(x_0).
$$

Ảnh RGB đầu ra thu được qua bộ giải mã VAE đóng băng $\mathcal{D}$ (sau khi khử chuẩn hoá $z_{\text{unscaled}} = x_K / 1.5305 + 0.0609$):
$$
\mathcal{I}_K(\theta; x_0, c) = \mathcal{D}\big(x_K(\theta; x_0, c)\big).
$$

### 1.3. Bài toán Căn chỉnh Quỹ đạo (Trajectory-Level Alignment Objective)

Cho một hàm phần thưởng (reward function) vô hướng $R(\mathcal{I}, c) \in \mathbb{R}$ phản ánh sở thích người dùng hoặc chất lượng ảnh–văn bản (ví dụ PickScore, HPSv2, verifier, hoặc reward hộp đen không khả vi). Mục tiêu căn chỉnh lý tưởng cho Flow Matching là cực đại hoá phần thưởng kỳ vọng ở trạng thái kết thúc (terminal reward) trên phân phối prompt $p(c)$ và nhiễu khởi đầu $p(x_0)$:
$$
\max_{\theta \in \Theta} \; J(\theta) \triangleq \mathbb{E}_{c \sim p(c), \, x_0 \sim \mathcal{N}(0, \mathbf{I}_D)} \Big[ R\big(\mathcal{D}(x_K(\theta; x_0, c)), \, c\big) \Big].
$$

> **Bản chất cốt lõi của khó khăn:** Hàm mục tiêu $J(\theta)$ phụ thuộc vào **trạng thái cuối $x_K$** sau chuỗi $K$ phép biến đổi phi tuyến $F_0, \dots, F_{K-1}$ qua mạng MMDiT 2.5B tham số, sau đó đi qua VAE $\mathcal{D}$ và mô hình phần thưởng $R$ (có thể không khả vi). Mọi phương pháp căn chỉnh Flow Matching hiện nay đều khác nhau ở **cách xấp xỉ hoặc vượt qua rào cản tính $\nabla_\theta J(\theta)$**.

---

## 2. Phân nhóm các Baseline trước & Phân tích Gap

Các phương pháp căn chỉnh Flow Matching / Diffusion trước ReCT-Flow có thể được phân thành **4 nhóm chính** theo bản chất mục tiêu tối ưu và cơ chế truyền tín hiệu phần thưởng:

```text
                      [ Căn chỉnh Mô hình Flow Matching ]
                                       │
     ┌──────────────────┬──────────────┴──────────────┬──────────────────┐
     ▼                  ▼                             ▼                  ▼
[Nhóm I: Offline   [Nhóm II: Online SDE         [Nhóm III: Online   [Nhóm IV: Direct
 Pairwise DPO]      Policy Gradient RL]          Deterministic DPO]  Backprop / Lookahead]
 • Flow-DPO         • Flow-GRPO                  • DGPO              • DRaFT / AlignProp
 • Diffusion-DPO    • DDPO / DanceGRPO                               • ReFL / FlowChef
 • Linear-DPO
```

---

### Nhóm I: Offline Pairwise Preference Optimization (`Flow-DPO`, Diffusion-DPO, Linear-DPO)

- **Cơ chế toán học (`experiment/baselines/flow_dpo.py`):**  
  Dựa trên tập cặp ảnh tĩnh $(x^w, x^l, c)$ được gán nhãn trước (ví dụ Pick-a-Pic v2), Flow-DPO thay tỷ số log-likelihood quỹ đạo (vốn bất khả thi do phải tính tích phân divergence $\int \operatorname{div}(v_\theta) d\sigma$) bằng biên sai số vận tốc tại một mức nhiễu ngẫu nhiên $\sigma$:
  $$
  \mathcal{L}_{\text{Flow-DPO}}(\theta) = -\mathbb{E}_{(x^w, x^l, c), \sigma, \epsilon} \left[ \log \sigma_{\text{sig}}\!\left( \beta \Big[ (\mathcal{E}_{\text{ref}}^w - \mathcal{E}_{\text{ref}}^l) - (\mathcal{E}_\theta^w - \mathcal{E}_\theta^l) \Big] \right) \right],
  $$
  trong đó $\mathcal{E}_\theta(x) = \frac{1}{D}\|v_\theta(x_\sigma, \sigma, c) - (x_{\text{noise}} - x)\|_2^2$.
- **Các khoảng trống (Gaps):**
  1. **Off-policy & Distribution Shift:** Dữ liệu $(x^w, x^l)$ được sinh bởi các mô hình cũ/khác (ví dụ SDXL/Dreamlike trong Pick-a-Pic), không nằm trên đa tạp quỹ đạo sinh ra bởi chính SD3.5 $\pi_\theta$. Khi $\theta$ cập nhật, sự lệch phân phối ngày càng lớn.
  2. **Mục tiêu đại diện gián tiếp (Surrogate Mismatch):** Tối ưu biên sai số vận tốc cục bộ tại từng điểm $\sigma$ không đảm bảo tăng phần thưởng terminal $R(\mathcal{D}(x_K), c)$ sau $K$ bước tích phân ODE.
  3. **Bỏ qua động lực học của bộ giải (Solver-Blind):** Không nhìn thấy sai số tích luỹ của bộ giải Euler rời rạc và tương tác với CFG trong quá trình sinh ảnh thực tế.

---

### Nhóm II: Online Stochastic Policy Gradient RL (`Flow-GRPO`, DDPO, DanceGRPO)

- **Cơ chế toán học (`experiment/baselines/flow_grpo.py`):**  
  Vì Flow ODE là tất định nên phân phối chuyển trạng thái là hàm Dirac $\delta(x_{k+1} - F_k(x_k))$, không thể tính $\log \pi_\theta(x_{k+1} \mid x_k)$ cho Policy Gradient. Flow-GRPO dùng tính đối ngẫu Fokker–Planck để chuyển ODE thành SDE tương đương biên:
  $$
  x_{k+1} = \mu_\theta(x_k, \sigma_k, c) + \sigma_{\text{noise}, k} \, \xi_k, \qquad \xi_k \sim \mathcal{N}(0, \mathbf{I}_D),
  $$
  sinh nhóm $G$ quỹ đạo, tính lợi thế chuẩn hoá nhóm $A_i = (r_i - \bar{r}) / (\operatorname{std}(r) + \varepsilon)$, rồi tối ưu hàm PPO clipped surrogate theo log-ratio Gaussian từng bước:
  $$
  \mathcal{L}_{\text{Flow-GRPO}}(\theta) = -\mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \min\big( \rho_{i,k}(\theta) A_i, \, \operatorname{clip}(\rho_{i,k}(\theta), 1-\epsilon_{\text{clip}}, 1+\epsilon_{\text{clip}}) A_i \big) \right].
  $$
- **Các khoảng trống (Gaps):**
  1. **Mâu thuẫn ODE–SDE (Trajectory Mismatch):** Để có log-likelihood, bắt buộc phải bơm nhiễu khuếch tán $\sigma_{\text{noise}, k}$ làm lệch quỹ đạo huấn luyện sang SDE, trong khi suy luận chuẩn của SD3.5 dùng **ODE tất định**. Bơm nhiễu ở mức nhiễu cao hoặc thấp dễ gây mờ/vỡ cấu trúc và đòi hỏi tinh chỉnh nhạy cảm hệ số `sde_noise_scale`.
  2. **Phương sai lớn & Chi phí nhóm cao:** Ước lượng REINFORCE/PPO theo nhóm dựa trên mẫu terminal mà không có thông tin đạo hàm cục bộ nên phương sai rất cao; đòi hỏi nhóm lớn ($G$ lớn) và phải replay nhiều bước (`subsample_steps`) có lưu trạng thái trung gian, rất nặng cho GPU VRAM hạn chế (như T4 16GB).
  3. **Không khai thác cấu trúc hình học tuyến tính của Flow Matching:** Coi bộ giải như một MDP hộp đen tổng quát, bỏ qua lợi thế đặc trưng của Rectified Flow là phép dự phóng tuyến tính sạch $\widehat{x}_{\text{data}} = x_\sigma - \sigma v_\theta$ cực rẻ và chính xác.

---

### Nhóm III: Online Deterministic Group Preference (`DGPO`)

- **Cơ chế toán học (`experiment/baselines/dgpo.py`):**  
  DGPO khắc phục việc bơm nhiễu SDE của Flow-GRPO bằng cách sinh nhóm $G$ ứng viên qua **ODE tất định có CFG**, chấm điểm reward để tính advantage $A_i$, rồi chọn một mức nhiễu ngẫu nhiên $\sigma$ để cập nhật loss kiểu DPO có trọng số advantage (không dùng CFG lúc backward):
  $$
  \mathcal{L}_{\text{DGPO}}(\theta) = -\log \sigma_{\text{sig}}\!\left( -\beta_{\text{dpo}} \cdot \frac{1}{G} \sum_{i=1}^G A_i \big( \mathcal{E}_\theta(x^{(i)}, \sigma) - \mathcal{E}_{\text{ref}}(x^{(i)}, \sigma) \big) \right).
  $$
- **Các khoảng trống (Gaps):**
  1. **Đứt gãy gán công trạng theo quỹ đạo (Credit-Assignment & Objective Mismatch):** Quá trình sinh ảnh đi qua quỹ đạo ODE $K$ bước có CFG, nhưng bước cập nhật lại re-noise ảnh kết thúc $x_K^{(i)}$ thành $(1-\sigma)x_K^{(i)} + \sigma \epsilon$ rồi khớp vận tốc tĩnh với `cfg=1.0`. Quá trình này không lan truyền đạo hàm của reward terminal qua chính bước chuyển ODE $F_k$, nên chỉ kéo phân phối biên một cách gián tiếp (tương tự self-distillation có trọng số).
  2. **Bất đối xứng CFG giữa rollout và train:** Rollout dùng `rollout_cfg_scale = 5.0` nhưng train cập nhật nhánh `cfg = 1.0`, tạo ra sự lệch giữa chính sách tạo mẫu và chính sách được tối ưu.
  3. **Nhạy cảm với tied rewards & kích thước nhóm:** Khi $G$ nhỏ (ví dụ $G = 2$ trên T4), tín hiệu so sánh dễ suy biến nếu hai mẫu có reward xấp xỉ nhau (code phải retry lấy mẫu lại khi $\operatorname{std}(r) \le 10^{-8}$).

---

### Nhóm IV: Direct Differentiable Backprop & One-Step Lookahead Guidance (DRaFT, AlignProp, ReFL, FlowChef)

- **Cơ chế toán học:**  
  Lan truyền ngược trực tiếp $\nabla_\theta R(\mathcal{D}(x_K(\theta)), c)$ qua chuỗi bước ODE + VAE + Reward Model, hoặc chỉ lấy đạo hàm qua ước lượng lookahead 1 bước $\widehat{x}_{\text{data}} = x_\sigma - \sigma v_\theta$.
- **Các khoảng trống (Gaps):**
  1. **Bùng nổ VRAM $\mathcal{O}(K)$ (Full Unrolling):** Lưu toàn bộ đồ thị tính toán qua $K$ bước MMDiT 2.5B + VAE là bất khả thi trên phần cứng giới hạn (16GB VRAM) và dễ bị gradient explosion/vanishing.
  2. **Phụ thuộc hoàn toàn vào Reward khả vi:** Không thể áp dụng cho reward hộp đen, reward rời rạc (OCR, đếm vật thể, trình kiểm chứng logic, VLM API, hoặc điểm đánh giá con người).
  3. **Lookahead Bias nghiêm trọng (nếu cắt cụt 1 bước):** Thay phần thưởng terminal $Q_k^{\text{full}}(a)$ bằng proxy 1 bước $Q_k^{\text{short}}(a) = R(\mathcal{D}(\widehat{x}_{\text{data}}), c)$ gây sai lệch hệ thống (bias) rất lớn ở vùng $\sigma$ cao vì $\widehat{x}_{\text{data}}$ bị mờ và khác xa ảnh thật sau khi hoàn tất phần đuôi quỹ đạo (suffix rollout).

---

### Bảng Tổng hợp So sánh Gap của 4 Nhóm Baseline

| Tiêu chí kỹ thuật & Lý thuyết | Nhóm I (`Flow-DPO`) | Nhóm II (`Flow-GRPO`) | Nhóm III (`DGPO`) | Nhóm IV (DRaFT / Lookahead) | **ReCT-Flow (Đề xuất)** |
|---|:---:|:---:|:---:|:---:|:---:|
| **On-policy** (trên phân phối $\pi_\theta$) | Không | Có | Có | Có | **Có** |
| **Giữ nguyên Flow ODE tất định** (không bơm nhiễu SDE) | Có | Không | Có | Có | **Có** |
| **Hỗ trợ Reward hộp đen / không khả vi** | N/A (cặp tĩnh) | Có | Có | Không | **Có** |
| **Gán công trạng trực tiếp qua Solver $F_k$** (không mismatch CFG/surrogate) | Không | Gián tiếp (SDE) | Không | Có (nếu unroll) | **Có (Exact VJP qua $F_k$)** |
| **Không cần Unroll chuỗi $K$ bước (VRAM $\mathcal{O}(1)$)** | Có | Trung bình | Có | Không ($\mathcal{O}(K)$) | **Có ($\mathcal{O}(1)$)** |
| **Triệt tiêu Lookahead Bias của Terminal Reward** | N/A | Có | Gián tiếp | Không (nếu 1-step) | **Có (Bernoulli–IPW)** |

---

## 3. Motivation & Cách ReCT-Flow bao phủ toàn bộ các Gap

### 3.1. Động lực cốt lõi (Motivation)

Từ phân tích 4 nhóm baseline trên, ta thấy một **tam đề (trilemma)** trung tâm trong căn chỉnh Flow Matching:
1. Nếu dùng **gradient giải tích (first-order)** qua quỹ đạo $K$ bước $\to$ tốn VRAM $\mathcal{O}(K)$ và bắt buộc reward khả vi (Nhóm IV).
2. Nếu dùng **Policy Gradient (RL)** để tránh backprop qua reward $\to$ phải phá vỡ ODE sang SDE gây mismatch và phương sai cao (Nhóm II), hoặc quay về matching vận tốc gián tiếp làm mất credit-assignment qua bộ giải (Nhóm I & III).
3. Nếu cắt cụt dùng **lookahead 1 bước** để tiết kiệm chi phí $\to$ rơi vào bias nghiêm trọng ở các bước đầu của quỹ đạo.

**Câu hỏi nghiên cứu trung tâm:**
> *Liệu có thể ước lượng trực tiếp đạo hàm của phần thưởng terminal $R(\mathcal{D}(x_K), c)$ dọc theo chính quỹ đạo Flow ODE tất định, với bộ nhớ $\mathcal{O}(1)$ (chỉ backprop qua 1 bước solver), hoạt động với mọi reward hộp đen (không cần khả vi), đồng thời tận dụng lookahead tuyến tính của Flow Matching để tiết kiệm chi phí mà **không mang bias của lookahead**?*

**ReCT-Flow** (*Residual-Corrected Terminal-Reward Flow*) giải quyết trọn vẹn bài toán này bằng **3 trụ cột toán học kết hợp chặt chẽ**:

### 3.2. Cách ReCT-Flow bao phủ từng Gap cụ thể

1. **Bao phủ Gap của Nhóm I (`Flow-DPO`) & Nhóm III (`DGPO`) — On-policy + Exact Solver Credit Assignment:**
   - Thay vì học trên tập cặp tĩnh hay re-noise ảnh cuối rồi khớp vận tốc ở `cfg=1.0`, ReCT-Flow chạy tiền tố quỹ đạo (prefix rollout) trực tiếp bằng chính $\pi_\theta$ với đúng `cfg_scale` của suy luận để lấy trạng thái $x_k$.
   - Hành động tại bước $k$ được định nghĩa chính là trạng thái kế tiếp $a_k = F_k(x_k; \theta, c)$, và đạo hàm hành động được truyền ngược qua **chính hàm chuyển solver $F_k$** bằng Vector-Jacobian Product (VJP). Nhờ **Bổ đề phân rã đạo hàm toàn phần theo quỹ đạo** (Định lý 5), lấy mẫu ngẫu nhiên bước $k \sim \pi$ kết hợp trọng số $1/\pi(k)$ khôi phục chính xác tổng đạo hàm của phần thưởng terminal theo $\theta$.

2. **Bao phủ Gap của Nhóm II (`Flow-GRPO`) — Giữ nguyên ODE tất định + Khai thác hình học Flow Matching:**
   - ReCT-Flow **không chuyển ODE thành SDE**; cả tiền tố (prefix) lẫn hậu tố (suffix) đều là Euler ODE tất định.
   - Không cần mật độ xác suất $\log \pi_\theta(x_{k+1} \mid x_k)$ vì ReCT-Flow ước lượng trực tiếp đạo hàm hàm giá trị hành động $\nabla_{a_k} Q_k(a_k)$ bằng sai phân đối xứng (antithetic finite difference).
   - Khai thác trực tiếp đẳng thức đường thẳng $\widehat{x}_{\text{data}} = a - \sigma_{k+1} v_\theta(a, \sigma_{k+1}, c)$ làm **biến kiểm soát (control variate)** rẻ tiền $G_L$ để giảm phương sai và giảm mạnh số lần gọi MMDiT (NFE).

3. **Bao phủ Gap của Nhóm IV (DRaFT / Lookahead Guidance) — VRAM $\mathcal{O}(1)$, Reward hộp đen, và Triệt tiêu Lookahead Bias:**
   - **VRAM $\mathcal{O}(1)$:** Toàn bộ tiền tố ($0 \to k$), các nhánh nhiễu động ($\pm \delta \epsilon$), lookahead, hậu tố ($k+1 \to K$), VAE và Reward đều chạy dưới `torch.no_grad()`. Đồ thị autograd chỉ mở duy nhất cho **1 lần gọi** $F_k(x_k; \theta, c)$ tại bước $k$.
   - **Không cần Reward khả vi:** Chỉ cần truy vấn giá trị vô hướng $R(\cdot, c)$ (zeroth-order).
   - **Triệt tiêu hoàn toàn Lookahead Bias:** Kết hợp bộ ước lượng ngắn $G_L$ (rẻ nhưng có bias) với bộ ước lượng hậu tố đầy đủ $G_H$ (đắt nhưng không có bias lookahead) qua cơ chế **hiệu chỉnh phần dư Bernoulli–IPW**:
     $$
     G_{\text{ReCT}} = G_L + \frac{B}{p} (G_H - G_L), \qquad B \sim \operatorname{Bernoulli}(p).
     $$
     Với xác suất $1 - p$ (mặc định $75\%$ khi $p = 0.25$), bỏ qua hoàn toàn suffix rollout; khi $B = 1$, phần dư $(G_H - G_L)$ được khuếch đại bởi $1/p$ để khử sạch bias của $G_L$ về mặt kỳ vọng ($\mathbb{E}_B[G_{\text{ReCT}} \mid G_L, G_H] = G_H$).

---

## 4. Formulation chi tiết của ReCT-Flow

### 4.1. Trạng thái, Hành động & Hàm Giá trị Hành động ($Q_k^{\text{full}}$ và $Q_k^{\text{short}}$)

Cố định ngữ cảnh $c$, nhiễu khởi đầu $x_0 \sim \mathcal{N}(0, \mathbf{I}_D)$, và lưới $\sigma_0 > \dots > \sigma_K = 0$.

1. **Tiền tố quỹ đạo (Prefix Rollout):** Tại bước $k \in \{0, \dots, K-1\}$, trạng thái hiện tại là:
   $$
   x_k = \left(F_{k-1} \circ \dots \circ F_0\right)(x_0), \qquad \text{(với } x_0 \text{ giữ nguyên khi } k = 0\text{)}.
   $$
2. **Hành động tại bước $k$:**
   $$
   a_k = F_k(x_k; \theta, c) = x_k + \Delta\sigma_k \, v_\theta^{\text{cfg}}(x_k, \sigma_k, c).
   $$
3. **Hàm giá trị hành động toàn phần (Full-Rollout Terminal Value $Q_k^{\text{full}}$):**  
   Gọi $\Phi_{k+1 \to K}(a; \theta, c) \triangleq (F_{K-1} \circ \dots \circ F_{k+1})(a)$ là phép tích phân hậu tố tất định từ bước $k+1$ đến $K$ (quy ước $\Phi_{K \to K}(a) = a$). Khi đó:
   $$
   Q_k^{\text{full}}(a) \triangleq R\Big( \mathcal{D}\big(\Phi_{k+1 \to K}(a; \theta, c)\big), \, c \Big).
   $$
4. **Hàm giá trị proxy ngắn hạn (Short Lookahead Value $Q_k^{\text{short}}$):**  
   Sử dụng phép dự phóng tuyến tính 1 bước từ mức nhiễu $\sigma_{k+1}$ về dữ liệu sạch $\sigma = 0$:
   $$
   \widehat{x}_{\text{data}}(a, \sigma_{k+1}) \triangleq \begin{cases} a - \sigma_{k+1} \, v_\theta^{\text{cfg}}(a, \sigma_{k+1}, c), & \text{nếu } k + 1 < K, \\ a, & \text{nếu } k + 1 = K, \end{cases}
   $$
   và định nghĩa:
   $$
   Q_k^{\text{short}}(a) \triangleq R\Big( \mathcal{D}\big(\widehat{x}_{\text{data}}(a, \sigma_{k+1})\big), \, c \Big).
   $$

### 4.2. Bộ ước lượng Sai phân Đối xứng (Antithetic Gaussian Finite Difference)

Lấy mẫu một vector hướng nhiễu Gaussian đẳng hướng độc lập $\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)$ và cố định bán kính nhiễu động $\delta > 0$ (mặc định $\delta = 0.05$). Tạo hai nhánh đối xứng quanh tâm hành động $a_k$:
$$
a_k^{(+)} = \operatorname{sg}(a_k) + \delta \epsilon, \qquad a_k^{(-)} = \operatorname{sg}(a_k) - \delta \epsilon,
$$
trong đó $\operatorname{sg}(\cdot)$ là toán tử stop-gradient (`detach()`).

Từ **cùng một hướng $\epsilon$** (common random numbers để tối đa hoá tương quan dương giữa $G_L$ và $G_H$), định nghĩa hai bộ ước lượng đạo hàm hành động:
$$
G_L \triangleq \frac{Q_k^{\text{short}}(a_k^{(+)}) - Q_k^{\text{short}}(a_k^{(-)})}{2\delta} \, \epsilon, \qquad
G_H \triangleq \frac{Q_k^{\text{full}}(a_k^{(+)}) - Q_k^{\text{full}}(a_k^{(-)})}{2\delta} \, \epsilon.
$$

### 4.3. Bộ ước lượng Hiệu chỉnh Phần dư Bernoulli–IPW ($G_{\text{ReCT}}$)

Lấy mẫu biến chỉ báo Bernoulli độc lập với mọi biến ngẫu nhiên khác $(c, x_0, k, \epsilon)$:
$$
B \sim \operatorname{Bernoulli}(p), \qquad p \in (0, 1].
$$

Bộ ước lượng đạo hàm hành động **ReCT** được định nghĩa là:
$$
G_{\text{ReCT}} \triangleq G_L + \frac{B}{p} \big( G_H - G_L \big) = \begin{cases} G_L, & \text{nếu } B = 0 \text{ (xác suất } 1 - p\text{)}, \\ G_L + \dfrac{1}{p}(G_H - G_L), & \text{nếu } B = 1 \text{ (xác suất } p\text{)}. \end{cases}
$$

### 4.4. Hàm Mất mát Đại diện VJP qua Bước Giải (Solver-Transition Policy Loss)

Lấy mẫu chỉ số bước $k \sim \pi$ trên $\{0, \dots, K-1\}$ với $\pi(k) > 0$ (mặc định phân phối đều $\pi(k) = 1/K$). Hàm mất mát đại diện của ReCT-Flow là:
$$
\mathcal{L}_{\text{policy}}(\theta) \triangleq -\frac{1}{\pi(k)} \left\langle F_k\big(\operatorname{sg}(x_k); \theta, c\big), \, \operatorname{sg}\big(G_{\text{ReCT}}\big) \right\rangle_F,
$$
trong đó $\langle U, V \rangle_F = \sum_{j=1}^D U_j V_j$ là tích vô hướng Frobenius trong $\mathbb{R}^D$.

Đạo hàm tự động (autograd) của $\mathcal{L}_{\text{policy}}(\theta)$ theo tham số LoRA $\theta$ cho chính xác:
$$
\nabla_\theta \mathcal{L}_{\text{policy}}(\theta) = -\frac{1}{\pi(k)} \left( \frac{\partial F_k(x_k; \theta, c)}{\partial \theta} \right)^\top G_{\text{ReCT}} = -\frac{\Delta \sigma_k}{\pi(k)} \left( \frac{\partial v_\theta^{\text{cfg}}(x_k, \sigma_k, c)}{\partial \theta} \right)^\top G_{\text{ReCT}}.
$$

---

## 5. Hệ thống Định lý & Chứng minh Đầy đủ

Dưới đây là 5 định lý cốt lõi tạo nên nền tảng lý thuyết của ReCT-Flow.

---

### Định lý 1 (Đẳng thức Dự phóng Tuyến tính Chính xác — Exact Linear Lookahead)

> **Phát biểu:** Với mọi $\sigma \in [0, 1]$ và mọi cặp $(x_{\text{data}}, x_{\text{noise}})$, nếu trường vận tốc đạt giá trị lý tưởng $v^*(x_\sigma, \sigma) = x_{\text{noise}} - x_{\text{data}}$ dọc đường nội suy $x_\sigma = (1 - \sigma) x_{\text{data}} + \sigma x_{\text{noise}}$, thì phép dự phóng 1 bước $\widehat{x}_{\text{data}}(x_\sigma, v^*) = x_\sigma - \sigma v^*(x_\sigma, \sigma)$ khôi phục chính xác tuyệt đối dữ liệu sạch:
> $$
> \widehat{x}_{\text{data}}(x_\sigma, v^*) = x_{\text{data}}, \qquad \forall \sigma \in [0, 1].
> $$

**Chứng minh:**  
Thay trực tiếp định nghĩa của $x_\sigma$ và $v^*$ vào $\widehat{x}_{\text{data}}$:
$$
\begin{aligned}
\widehat{x}_{\text{data}}(x_\sigma, v^*) &= x_\sigma - \sigma v^*(x_\sigma, \sigma) \\
&= \big[ (1 - \sigma) x_{\text{data}} + \sigma x_{\text{noise}} \big] - \sigma \big[ x_{\text{noise}} - x_{\text{data}} \big] \\
&= (1 - \sigma) x_{\text{data}} + \sigma x_{\text{noise}} - \sigma x_{\text{noise}} + \sigma x_{\text{data}} \\
&= (1 - \sigma + \sigma) x_{\text{data}} = x_{\text{data}}. \qquad \blacksquare
\end{aligned}
$$

**Ý nghĩa:** Khác với công thức Tweedie của DDPM ($\widehat{x}_0 = (x_t - \sqrt{1 - \bar{\alpha}_t}\epsilon)/\sqrt{\bar{\alpha}_t}$) bị kỳ dị khi $\bar{\alpha}_t \to 0$, lookahead của Rectified Flow hoàn toàn tuyến tính và không có kỳ dị tại $\sigma \to 1$. Khi quỹ đạo gần thẳng (đặc trưng của SD3.5), $Q_k^{\text{short}} \approx Q_k^{\text{full}}$, do đó $G_L$ trở thành một **control variate tương quan cao** với $G_H$.

---

### Định lý 2 (Tính Không chệch của Sai phân Đối xứng đối với Hàm Làm trơn Gaussian & Sai số bậc $\mathcal{O}(\delta^2)$)

Với bất kỳ hàm khả tích $Q : \mathbb{R}^D \to \mathbb{R}$ tăng trưởng đa thức và $\delta > 0$, định nghĩa **hàm giá trị làm trơn Gaussian (Gaussian-smoothed value)**:
$$
Q_\delta(a) \triangleq \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)} \big[ Q(a + \delta \epsilon) \big] = \int_{\mathbb{R}^D} Q(a + \delta u) \, \phi(u) \, du,
$$
trong đó $\phi(u) = (2\pi)^{-D/2} \exp\!\left(-\frac{1}{2}\|u\|_2^2\right)$ là hàm mật độ Gaussian chuẩn trên $\mathbb{R}^D$.

> **Phát biểu:**
> 1. *(Đẳng thức Stein đối xứng):* Với $\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)$, bộ ước lượng sai phân đối xứng $G(a; \epsilon) = \dfrac{Q(a + \delta\epsilon) - Q(a - \delta\epsilon)}{2\delta}\epsilon$ là **ước lượng không chệch chính xác** của $\nabla_a Q_\delta(a)$:
>    $$
>    \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)} \left[ \frac{Q(a + \delta\epsilon) - Q(a - \delta\epsilon)}{2\delta} \, \epsilon \right] = \nabla_a Q_\delta(a).
>    $$
> 2. *(Khử thành phần chẵn & Chặn sai số làm trơn):* Nếu $Q \in C^3(\mathbb{R}^D)$ có đạo hàm bậc ba bị chặn (hoặc Hessian $L_H$-Lipschitz: $\|\nabla^2 Q(y) - \nabla^2 Q(a)\|_{\text{op}} \le L_H \|y - a\|_2$), thì sai số giữa đạo hàm làm trơn và đạo hàm thật là bậc hai $\mathcal{O}(\delta^2)$:
>    $$
>    \big\| \nabla_a Q_\delta(a) - \nabla_a Q(a) \big\|_2 \le \frac{L_H \, \delta^2}{2} \, (D + 2)^{3/2}.
>    $$
>    Đặc biệt, với mọi hàm bậc hai $Q(y) = \frac{1}{2} y^\top A y + b^\top y + c_0$, sai phân đối xứng khôi phục chính xác $\nabla_a Q_\delta(a) = \nabla_a Q(a)$ với sai số bằng $0$ cho mọi $\delta > 0$.

**Chứng minh:**

*Phần 1 (Bổ đề Stein & tính đối xứng):*  
Đổi biến $y = a + \delta u$ (suy ra $u = (y - a)/\delta$, $du = \delta^{-D} dy$), ta viết lại:
$$
Q_\delta(a) = \frac{1}{(2\pi \delta^2)^{D/2}} \int_{\mathbb{R}^D} Q(y) \exp\!\left( -\frac{\|y - a\|_2^2}{2\delta^2} \right) dy.
$$
Lấy đạo hàm theo $a$ (được phép đưa vào trong dấu tích phân nhờ điều kiện tăng trưởng đa thức của $Q$ và suy giảm hàm mũ của nhân Gaussian):
$$
\begin{aligned}
\nabla_a Q_\delta(a) &= \frac{1}{(2\pi \delta^2)^{D/2}} \int_{\mathbb{R}^D} Q(y) \frac{y - a}{\delta^2} \exp\!\left( -\frac{\|y - a\|_2^2}{2\delta^2} \right) dy \\
&= \int_{\mathbb{R}^D} Q(a + \delta u) \frac{u}{\delta} \, \phi(u) \, du = \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)} \left[ \frac{Q(a + \delta \epsilon)}{\delta} \, \epsilon \right].
\end{aligned}
$$
Vì phân phối $\mathcal{N}(0, \mathbf{I}_D)$ đối xứng qua gốc toạ độ ($\epsilon \stackrel{d}{=} -\epsilon$), thay $\epsilon \mapsto -\epsilon$ cho ta:
$$
\nabla_a Q_\delta(a) = \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)} \left[ \frac{Q(a - \delta \epsilon)}{\delta} \, (-\epsilon) \right] = \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)} \left[ -\frac{Q(a - \delta \epsilon)}{\delta} \, \epsilon \right].
$$
Cộng hai đẳng thức trên rồi chia cho $2$:
$$
\nabla_a Q_\delta(a) = \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)} \left[ \frac{Q(a + \delta\epsilon) - Q(a - \delta\epsilon)}{2\delta} \, \epsilon \right].
$$
Lưu ý rằng ngay cả khi $Q$ **không khả vi** (chỉ cần khả tích Borel), hàm làm trơn $Q_\delta$ vẫn khả vi vô hạn ($C^\infty$) và đẳng thức trên vẫn đúng tuyệt đối.

*Phần 2 (Khai triển Taylor & chặn sai số $\mathcal{O}(\delta^2)$):*  
Với $Q \in C^3$ có Hessian $L_H$-Lipschitz, khai triển Taylor bậc 2 với phần dư dạng tích phân quanh $a$:
$$
Q(a \pm \delta \epsilon) = Q(a) \pm \delta \langle \nabla Q(a), \epsilon \rangle + \frac{\delta^2}{2} \epsilon^\top \nabla^2 Q(a) \epsilon + R_{\pm}(\delta \epsilon),
$$
trong đó phần dư bậc ba thoả mãn $|R_{\pm}(\delta\epsilon)| \le \frac{L_H}{6} \delta^3 \|\epsilon\|_2^3$.  
Trừ hai khai triển cho nhau, cả số hạng hằng $Q(a)$ **lẫn số hạng bậc hai** $\frac{\delta^2}{2}\epsilon^\top \nabla^2 Q(a) \epsilon$ đều triệt tiêu hoàn toàn:
$$
\frac{Q(a + \delta\epsilon) - Q(a - \delta\epsilon)}{2\delta} = \langle \nabla Q(a), \epsilon \rangle + \frac{R_+(\delta\epsilon) - R_-(\delta\epsilon)}{2\delta}.
$$
Nhân hai vế với $\epsilon$ rồi lấy kỳ vọng (sử dụng $\mathbb{E}[\epsilon \epsilon^\top] = \mathbf{I}_D$):
$$
\nabla_a Q_\delta(a) = \mathbb{E}\big[\epsilon \epsilon^\top\big] \nabla Q(a) + \mathbb{E}\left[ \frac{R_+(\delta\epsilon) - R_-(\delta\epsilon)}{2\delta} \, \epsilon \right] = \nabla Q(a) + \mathbb{E}\left[ \frac{R_+(\delta\epsilon) - R_-(\delta\epsilon)}{2\delta} \, \epsilon \right].
$$
Lấy chuẩn Euclid và áp dụng bất đẳng thức Jensen:
$$
\big\| \nabla_a Q_\delta(a) - \nabla Q(a) \big\|_2 \le \mathbb{E}\left[ \frac{|R_+(\delta\epsilon)| + |R_-(\delta\epsilon)|}{2\delta} \|\epsilon\|_2 \right] \le \frac{L_H \delta^2}{6} \, \mathbb{E}\big[\|\epsilon\|_2^4\big].
$$
Với $\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)$, ta có $\|\epsilon\|_2^2 \sim \chi_D^2$, suy ra $\mathbb{E}[\|\epsilon\|_2^4] = D(D + 2) < (D+2)^2$ (và dùng chặn chặt hơn qua đạo hàm của $Q_\delta$: $\nabla Q_\delta(a) - \nabla Q(a) = \mathbb{E}[\nabla Q(a + \delta\epsilon) - \nabla Q(a) - \delta \nabla^2 Q(a)\epsilon]$ với $\|\nabla Q(a+\delta\epsilon) - \nabla Q(a) - \delta\nabla^2 Q(a)\epsilon\|_2 \le \frac{L_H}{2}\delta^2 \|\epsilon\|_2^2$, cho ra ngay chặn chặt hơn nữa $\frac{L_H \delta^2}{2} D$, độc lập thậm chí mạnh hơn $(D+2)^{3/2}$):
$$
\big\| \nabla_a Q_\delta(a) - \nabla Q(a) \big\|_2 \le \frac{L_H \delta^2}{2} \, \mathbb{E}\big[\|\epsilon\|_2^2\big] = \frac{L_H \delta^2 D}{2} \le \frac{L_H \delta^2}{2}(D+2)^{3/2}. \qquad \blacksquare
$$

---

### Định lý 3 (Tính Không chệch có Điều kiện & Toàn phần của Hiệu chỉnh Bernoulli–IPW)

> **Phát biểu:** Cho $p \in (0, 1]$ và $B \sim \operatorname{Bernoulli}(p)$ độc lập với $(c, x_0, k, \epsilon)$. Khi đó:
> 1. *(Không chệch có điều kiện theo $B$):* Với mọi $G_L, G_H$ bất kỳ,
>    $$
>    \mathbb{E}_B\big[ G_{\text{ReCT}} \mid G_L, G_H \big] = G_H.
>    $$
> 2. *(Không chệch toàn phần đối với đạo hàm làm trơn của Terminal Reward):*
>    $$
>    \mathbb{E}_{B, \epsilon}\big[ G_{\text{ReCT}} \mid x_k, c \big] = \nabla_{a_k} Q_{k, \delta}^{\text{full}}(a_k).
>    $$

**Chứng minh:**

1. Do $B \perp\!\!\!\perp (G_L, G_H)$ và $\mathbb{E}[B] = 1 \cdot p + 0 \cdot (1 - p) = p$, áp dụng tính tuyến tính của kỳ vọng có điều kiện:
   $$
   \begin{aligned}
   \mathbb{E}_B\big[ G_{\text{ReCT}} \mid G_L, G_H \big] &= \mathbb{E}_B\left[ G_L + \frac{B}{p}(G_H - G_L) \,\middle|\, G_L, G_H \right] \\
   &= G_L + \frac{\mathbb{E}_B[B]}{p} (G_H - G_L) \\
   &= G_L + \frac{p}{p} (G_H - G_L) = G_H.
   \end{aligned}
   $$
2. Áp dụng luật kỳ vọng lặp (Law of Iterated Expectations) theo $\epsilon$ và Định lý 2 (Phần 1) cho $Q = Q_k^{\text{full}}$:
   $$
   \mathbb{E}_{B, \epsilon}\big[ G_{\text{ReCT}} \mid x_k, c \big] = \mathbb{E}_\epsilon\Big[ \mathbb{E}_B\big[ G_{\text{ReCT}} \mid G_L, G_H \big] \,\Big|\, x_k, c \Big] = \mathbb{E}_\epsilon\big[ G_H \mid x_k, c \big] = \nabla_{a_k} Q_{k, \delta}^{\text{full}}(a_k). \qquad \blacksquare
   $$

> **Lưu ý về điều kiện độc lập:** Đẳng thức $\mathbb{E}_B[B \mid G_L, G_H] = p$ chỉ đúng khi quyết định chạy full rollout ($B$) được lấy mẫu **độc lập trước** hoặc không phụ thuộc vào giá trị của $G_L, G_H$. Nếu chọn chạy full rollout dựa trên độ lớn $\|G_L\|$ mà không điều chỉnh trọng số propensity tương ứng sẽ gây selection bias.

---

### Định lý 4 (Phân rã Phương sai Tổng, Điều kiện Giảm Phương sai & Xác suất Hiệu chỉnh Tối ưu $p^*$)

Gọi $\mathcal{V}(G) \triangleq \operatorname{Tr}(\operatorname{Cov}(G)) = \mathbb{E}[\|G - \mathbb{E}[G]\|_2^2]$ là tổng phương sai của bộ ước lượng vector $G$.

> **Phát biểu:**
> 1. *(Phân rã phương sai chính xác):* Cố định $(x_k, c)$, tổng phương sai của $G_{\text{ReCT}}$ thoả mãn:
>    $$
>    \mathcal{V}(G_{\text{ReCT}}) = \mathcal{V}(G_H) + \frac{1 - p}{p} \, \mathbb{E}_\epsilon\Big[ \|G_H - G_L\|_2^2 \Big].
>    $$
> 2. *(Tối ưu hoá Chi phí × Phương sai — Cost-Normalized Variance):* Giả sử chi phí tính cố định (prefix + 2 nhánh lookahead $G_L$ + 1 bước VJP) là $c_0 > 0$ và chi phí bổ sung khi chạy 2 nhánh full suffix rollout ($G_H$) là $c_{\text{full}} > 0$. Chi phí kỳ vọng mỗi bước là $C(p) = c_0 + p \, c_{\text{full}}$. Khi đó tích $\Psi(p) = C(p) \cdot \mathcal{V}(G_{\text{ReCT}})$ đạt cực tiểu duy nhất trên $(0, 1]$ tại:
>    $$
>    p^* = \min\!\left( 1, \; \sqrt{ \frac{c_0 \cdot \Delta_{\text{res}}}{c_{\text{full}} \cdot \max\big(\mathcal{V}(G_H) - \Delta_{\text{res}}, \, 0\big)} } \right),
>    $$
>    với $\Delta_{\text{res}} \triangleq \mathbb{E}_\epsilon[\|G_H - G_L\|_2^2]$.  
>    Đặc biệt, ReCT-Flow ($p < 1$) **đạt phương sai thấp hơn hẳn** Full-Rollout FD ($p = 1$) ở cùng ngân sách tính toán (NFE) khi và chỉ khi:
>    $$
>    \frac{\mathbb{E}_\epsilon\big[\|G_H - G_L\|_2^2\big]}{\mathcal{V}(G_H)} < \frac{c_{\text{full}}}{c_0 + c_{\text{full}}}.
>    $$

**Chứng minh:**

*Phần 1 (Luật phương sai toàn phần — Law of Total Variance):*  
Cho $\mathcal{F} = \sigma(G_L, G_H)$. Với mọi vector ngẫu nhiên, ta có phân rã:
$$
\operatorname{Cov}(G_{\text{ReCT}}) = \operatorname{Cov}_\epsilon\!\Big( \mathbb{E}_B[G_{\text{ReCT}} \mid \mathcal{F}] \Big) + \mathbb{E}_\epsilon\!\Big[ \operatorname{Cov}_B(G_{\text{ReCT}} \mid \mathcal{F}) \Big].
$$
Từ Định lý 3, $\mathbb{E}_B[G_{\text{ReCT}} \mid \mathcal{F}] = G_H$, nên số hạng thứ nhất chính là $\operatorname{Cov}(G_H)$.  
Với số hạng thứ hai, do $G_L, G_H$ là hằng số khi điều kiện theo $\mathcal{F}$ và $\operatorname{Var}(B) = p(1 - p)$:
$$
\operatorname{Cov}_B(G_{\text{ReCT}} \mid \mathcal{F}) = \operatorname{Cov}_B\!\left(\frac{B}{p}(G_H - G_L) \,\middle|\, \mathcal{F}\right) = \frac{p(1-p)}{p^2} (G_H - G_L)(G_H - G_L)^\top = \frac{1-p}{p} (G_H - G_L)(G_H - G_L)^\top.
$$
Lấy vết (trace) hai vế và lấy kỳ vọng theo $\epsilon$:
$$
\mathcal{V}(G_{\text{ReCT}}) = \operatorname{Tr}(\operatorname{Cov}(G_H)) + \frac{1-p}{p} \, \mathbb{E}_\epsilon\big[\|G_H - G_L\|_2^2\big] = \mathcal{V}(G_H) + \frac{1-p}{p} \Delta_{\text{res}}.
$$

*Phần 2 (Tối ưu hoá $p^*$ bằng bất đẳng thức AM–GM / Cauchy–Schwarz):*  
Đặt $V_0 \triangleq \mathcal{V}(G_H) - \Delta_{\text{res}}$. Ta viết lại $\mathcal{V}(G_{\text{ReCT}}) = V_0 + \frac{\Delta_{\text{res}}}{p}$. Khi đó:
$$
\Psi(p) = (c_0 + p \, c_{\text{full}}) \left( V_0 + \frac{\Delta_{\text{res}}}{p} \right) = c_0 V_0 + c_{\text{full}} \Delta_{\text{res}} + p \, c_{\text{full}} V_0 + \frac{c_0 \Delta_{\text{res}}}{p}.
$$
- Nếu $V_0 > 0$: Hàm $g(p) = p \, c_{\text{full}} V_0 + \frac{c_0 \Delta_{\text{res}}}{p}$ lồi chặt trên $(0, \infty)$. Đạo hàm $g'(p) = c_{\text{full}} V_0 - \frac{c_0 \Delta_{\text{res}}}{p^2} = 0$ cho nghiệm duy nhất $p_{\text{unc}} = \sqrt{\frac{c_0 \Delta_{\text{res}}}{c_{\text{full}} V_0}}$. Chiếu lên $(0, 1]$ thu được $p^* = \min(1, p_{\text{unc}})$.
- Để tồn tại $p < 1$ tốt hơn $p = 1$, cần $p_{\text{unc}} < 1 \iff c_0 \Delta_{\text{res}} < c_{\text{full}} (\mathcal{V}(G_H) - \Delta_{\text{res}}) \iff (c_0 + c_{\text{full}}) \Delta_{\text{res}} < c_{\text{full}} \mathcal{V}(G_H)$, tức là:
  $$
  \frac{\Delta_{\text{res}}}{\mathcal{V}(G_H)} < \frac{c_{\text{full}}}{c_0 + c_{\text{full}}}. \qquad \blacksquare
  $$

**Ý nghĩa thực tế trên SD3.5-Medium:** Vì đường chảy Rectified Flow gần thẳng, $G_L$ bám sát $G_H$ ($\Delta_{\text{res}} \ll \mathcal{V}(G_H)$), trong khi chi phí hậu tố $c_{\text{full}}$ chiếm tỷ trọng lớn trong tổng chi phí (trung bình $\approx K - 1$ lần gọi MMDiT cho hai nhánh). Do đó điều kiện hiệu quả thoả mãn dễ dàng, cho phép chọn $p \in [0.2, 0.3]$ (mặc định $p = 0.25$) để giảm mạnh chi phí rollout mà vẫn giữ phương sai thấp và không bias.

---

### Định lý 5 (Phân rã Đạo hàm Toàn phần Quỹ đạo, Tính Không chệch của Lấy mẫu Bước $1/\pi(k)$ & Dấu Chính xác của Solver VJP)

> **Phát biểu:**
> 1. *(Phân rã đạo hàm toàn phần theo quỹ đạo — Exact Trajectory Chain Rule):* Với quỹ đạo tất định $x_{k+1} = F_k(x_k; \theta, c)$ ($k = 0, \dots, K-1$) và hàm phần thưởng khả vi $R(\mathcal{D}(x_K), c)$, đạo hàm toàn phần theo tham số dùng chung $\theta$ bằng chính xác tổng các VJP cục bộ từng bước:
>    $$
>    \nabla_\theta R\big(\mathcal{D}(x_K(\theta)), c\big) = \sum_{k=0}^{K-1} \left( \frac{\partial F_k(x_k; \theta, c)}{\partial \theta} \right)^\top \nabla_{a_k} Q_k^{\text{full}}(a_k)\Big|_{a_k = x_{k+1}}.
>    $$
> 2. *(Tính không chệch của Surrogate Loss với trọng số $1/\pi(k)$):* Với $k \sim \pi$ ($\pi(k) > 0, \sum_{k=0}^{K-1}\pi(k) = 1$) độc lập với $(B, \epsilon)$, âm đạo hàm của $\mathcal{L}_{\text{policy}}(\theta)$ là ước lượng không chệch của tổng đạo hàm quỹ đạo đã làm trơn Gaussian:
>    $$
>    \mathbb{E}_{k \sim \pi, B, \epsilon}\Big[ -\nabla_\theta \mathcal{L}_{\text{policy}}(\theta) \,\Big|\, x_0, c \Big] = \sum_{k=0}^{K-1} \left( \frac{\partial F_k(x_k; \theta, c)}{\partial \theta} \right)^\top \nabla_{a_k} Q_{k, \delta}^{\text{full}}(a_k).
>    $$
> 3. *(Tính đúng dấu tự động dưới Reverse-$\sigma$):* Vì $\Delta \sigma_k = \sigma_{k+1} - \sigma_k < 0$, một bước gradient descent $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}_{\text{policy}}(\theta)$ dịch chuyển trạng thái kế tiếp $a_k$ theo chiều **dương** của $G_{\text{ReCT}}$ (tức là tăng phần thưởng — reward ascent):
>    $$
>    \Delta a_k = \frac{\partial F_k}{\partial \theta} \Delta\theta + \mathcal{O}(\eta^2) = +\frac{\eta}{\pi(k)} \left( \frac{\partial F_k}{\partial \theta} \right) \left( \frac{\partial F_k}{\partial \theta} \right)^\top G_{\text{ReCT}} + \mathcal{O}(\eta^2),
>    $$
>    với $\langle \Delta a_k, G_{\text{ReCT}} \rangle \ge 0$ (chặt $> 0$ khi $G_{\text{ReCT}} \notin \ker\big((\partial F_k / \partial \theta)^\top\big)$).

**Chứng minh:**

*Phần 1 (Quy tắc dây chuyền tổng thể / Backpropagation Through Time):*  
Gọi $J_{k} = \frac{\partial x_{k+1}}{\partial x_k} = \frac{\partial F_k}{\partial x_k}$ và $B_k = \frac{\partial F_k(x_k; \theta, c)}{\partial \theta}$ (đạo hàm riêng theo tham số $\theta$ xuất hiện trực tiếp tại bước $k$, giữ $x_k$ cố định).  
Bằng quy nạp theo $k$, đạo hàm toàn phần của $x_K$ theo $\theta$ là:
$$
\frac{d x_K}{d \theta} = \sum_{k=0}^{K-1} \left( \prod_{j=K-1}^{k+1} J_j \right) B_k = \sum_{k=0}^{K-1} \frac{\partial \Phi_{k+1 \to K}(x_{k+1})}{\partial x_{k+1}} \cdot \frac{\partial F_k(x_k; \theta, c)}{\partial \theta}.
$$
Nhân chuyển vị vào $\nabla_{x_K} R(\mathcal{D}(x_K), c)$ và nhận ra rằng $\left(\frac{\partial \Phi_{k+1 \to K}(a_k)}{\partial a_k}\right)^\top \nabla_{x_K} R(\mathcal{D}(x_K), c) = \nabla_{a_k} Q_k^{\text{full}}(a_k)$:
$$
\nabla_\theta R\big(\mathcal{D}(x_K(\theta)), c\big) = \left(\frac{d x_K}{d\theta}\right)^\top \nabla_{x_K} R = \sum_{k=0}^{K-1} \left( \frac{\partial F_k(x_k; \theta, c)}{\partial \theta} \right)^\top \nabla_{a_k} Q_k^{\text{full}}(a_k).
$$
Đẳng thức này cho thấy **không cần backprop qua suffix** khi ta lấy tổng (hoặc kỳ vọng có trọng số $1/\pi(k)$) trên mọi bước $k \in \{0, \dots, K-1\}$: đóng góp của $\theta$ ở các bước sau $j > k$ được tính đầy đủ khi chỉ số lấy mẫu rơi vào bước $j$.

*Phần 2 (Kỳ vọng theo $k, B, \epsilon$):*  
Từ định nghĩa $\mathcal{L}_{\text{policy}}(\theta) = -\frac{1}{\pi(k)} \langle F_k(\operatorname{sg}(x_k); \theta, c), \operatorname{sg}(G_{\text{ReCT}}) \rangle_F$, lấy đạo hàm theo $\theta$:
$$
-\nabla_\theta \mathcal{L}_{\text{policy}}(\theta) = \frac{1}{\pi(k)} \left( \frac{\partial F_k(x_k; \theta, c)}{\partial \theta} \right)^\top G_{\text{ReCT}}.
$$
Lấy kỳ vọng theo $(B, \epsilon)$ trước (cố định $k$, dùng Định lý 3), sau đó lấy kỳ vọng theo $k \sim \pi$:
$$
\begin{aligned}
\mathbb{E}_{k \sim \pi, B, \epsilon}\Big[ -\nabla_\theta \mathcal{L}_{\text{policy}}(\theta) \,\Big|\, x_0, c \Big] &= \sum_{k=0}^{K-1} \pi(k) \cdot \frac{1}{\pi(k)} \left( \frac{\partial F_k(x_k; \theta, c)}{\partial \theta} \right)^\top \mathbb{E}_{B, \epsilon}\big[ G_{\text{ReCT}} \mid x_k, c \big] \\
&= \sum_{k=0}^{K-1} \left( \frac{\partial F_k(x_k; \theta, c)}{\partial \theta} \right)^\top \nabla_{a_k} Q_{k, \delta}^{\text{full}}(a_k).
\end{aligned}
$$

*Phần 3 (Dấu cập nhật & Reward Ascent):*  
Với bước cập nhật $\Delta\theta = -\eta \nabla_\theta \mathcal{L}_{\text{policy}}(\theta) = +\frac{\eta}{\pi(k)} \left(\frac{\partial F_k}{\partial \theta}\right)^\top G_{\text{ReCT}}$, biến thiên bậc nhất của hành động $a_k = F_k(x_k; \theta, c)$ là:
$$
\Delta a_k = \frac{\partial F_k}{\partial \theta} \Delta\theta + \mathcal{O}(\eta^2) = +\frac{\eta}{\pi(k)} \underbrace{\left(\frac{\partial F_k}{\partial \theta}\right) \left(\frac{\partial F_k}{\partial \theta}\right)^\top}_{\succeq \, 0 \text{ (bán xác định dương)}} G_{\text{ReCT}} + \mathcal{O}(\eta^2).
$$
Nhân vô hướng với $G_{\text{ReCT}}$:
$$
\langle \Delta a_k, G_{\text{ReCT}} \rangle = \frac{\eta}{\pi(k)} \left\| \left(\frac{\partial F_k}{\partial \theta}\right)^\top G_{\text{ReCT}} \right\|_2^2 + \mathcal{O}(\eta^2) \ge 0.
$$
Cụ thể trong reverse-$\sigma$, vì $F_k = x_k - |\Delta\sigma_k| v_\theta^{\text{cfg}}$, ma trận $\frac{\partial F_k}{\partial \theta} = -|\Delta\sigma_k|\frac{\partial v_\theta^{\text{cfg}}}{\partial \theta}$ tự động đảo dấu đạo hàm lên $v_\theta^{\text{cfg}}$, khiến $\Delta v_\theta^{\text{cfg}}$ đi ngược chiều $G_{\text{ReCT}}$ để $a_k = x_k - |\Delta\sigma_k| v_\theta^{\text{cfg}}$ đi **cùng chiều** $+G_{\text{ReCT}}$. $\blacksquare$

---

## 6. Thuật toán & Đối chiếu Mã nguồn

Toàn bộ công thức ở Mục 4–5 ánh xạ 1–1 với cài đặt trong `experiment/baselines/rect_flow.py`:

| Thành phần toán học | Hàm / Biến trong `experiment/baselines/rect_flow.py` | Giá trị mặc định (Protocol SD3.5) |
|---|---|---|
| $F_k(x_k; \theta, c) = x_k + \Delta\sigma_k v_\theta^{\text{cfg}}$ | `_transition(x, j, pred)` + `SD35DenoiserWrapper(..., cfg_scale=5.0)` | `rollout_steps = 8`, `cfg = 5.0` |
| $\widehat{x}_{\text{data}}(a, \sigma_{k+1}) = a - \sigma_{k+1} v_\theta^{\text{cfg}}$ | `_lookahead(x, k + 1, ctx)` | $1$ lần gọi MMDiT / nhánh |
| $\Phi_{k+1 \to K}(a)$ | `_rollout(x, k + 1, n_rollout, ctx)` | $(K - k - 1)$ lần gọi MMDiT / nhánh |
| $G_L, G_H, G_{\text{ReCT}}$ | `estimate_action_gradient(center, direction, delta, p_full, ...)` | `delta = 0.05`, `p_full = 0.25` |
| $\mathcal{L}_{\text{policy}}(\theta)$ | `policy_loss(next_state, est.gradient, 1.0 / float(n_rollout))` | $\pi(k) = 1/K = 1/8$ |
| Tối ưu hoá LoRA | `AdamW(lora_params, lr=1e-5)` + `clip_grad_norm_(..., max_norm=1.0)` | `rank = 8`, `alpha = 8.0`, `steps = 100` |

### Mã giả chuẩn (Algorithm: ReCT-Flow Training Loop)

```text
Đầu vào: Mô hình MMDiT đóng băng + LoRA tham số θ, VAE D, Reward R,
         lưới nhiễu σ_0 > ... > σ_K = 0, bước δ > 0, xác suất p ∈ (0, 1], lr η.

Lặp t = 1, ..., T:
  1. Lấy mẫu prompt c, nhiễu khởi đầu x_0 ~ N(0, I_D), và bước k ~ Uniform{0, ..., K-1} (π(k) = 1/K).
  2. [no_grad] Chạy tiền tố ODE: x_k ← (F_{k-1} ∘ ... ∘ F_0)(x_0; θ, c).
  3. [no_grad] Tính tâm hành động: a_k ← F_k(x_k; θ, c).
  4. Lấy mẫu hướng nhiễu ε ~ N(0, I_D); tạo a_k^(±) ← a_k ± δ ε.
  5. [no_grad] Tính proxy lookahead 1 bước cho cả hai nhánh:
        r_short^(±) ← R(D(Lookahead(a_k^(±), σ_{k+1})), c)
        G_L ← ((r_short^(+) - r_short^(-)) / (2δ)) · ε
  6. Lấy mẫu độc lập B ~ Bernoulli(p):
        Nếu B = 1:
          [no_grad] Chạy hậu tố ODE đầy đủ (k+1 → K) cho cả hai nhánh:
            r_full^(±) ← R(D(Φ_{k+1→K}(a_k^(±))), c)
            G_H ← ((r_full^(+) - r_full^(-)) / (2δ)) · ε
          G_ReCT ← G_L + (1/p) · (G_H - G_L)
        Ngược lại (B = 0):
          G_ReCT ← G_L
  7. [with_grad] Tính lại duy nhất 1 bước chuyển có autograd:
        â_k ← F_k(sg(x_k); θ, c)
        L_policy(θ) ← -(1 / π(k)) · ⟨â_k, sg(G_ReCT)⟩_F
  8. Lan truyền ngược ∇_θ L_policy(θ), cắt chuẩn gradient LoRA (max_norm = 1.0),
     cập nhật θ bằng AdamW.
```

---

## 7. Biên giới Lý thuyết & Lưu ý Thực nghiệm

Để đảm bảo tính trung thực khoa học (nhất quán với `docs/RECT_FLOW_README.md`), cần phân biệt rạch ròi giữa các khẳng định đã được chứng minh và các yếu tố thực nghiệm:

1. **Đạo hàm của Hàm Làm trơn $Q_\delta$, không phải $Q$ gốc:**  
   Định lý 2 và 3 chứng minh $G_{\text{ReCT}}$ là ước lượng **không chệch của $\nabla_{a_k} Q_{k,\delta}^{\text{full}}(a_k)$** (với bán kính làm trơn $\delta > 0$), không phải khẳng định không bias đối với $\nabla Q^{\text{full}}$ ở $\delta$ hữu hạn. Khi $\delta$ nhỏ, sai số làm trơn là $\mathcal{O}(\delta^2)$, nhưng nếu $\delta$ quá nhỏ sẽ gây mất độ chính xác số học trong `float16` ở MMDiT/VAE.
2. **Phương sai theo số chiều $D$ của Zeroth-Order Estimator:**  
   Sai phân hữu hạn ngẫu nhiên trên không gian $D = 65{,}536$ chiều có phương sai tỷ lệ với $D$ cho một hướng đơn lẻ $\epsilon$. Trong thực tế, việc kết hợp (a) control variate $G_L$, (b) cắt chuẩn gradient trên tham số LoRA (`max_grad_norm = 1.0`), và (c) chuẩn hoá bậc hai theo tọa độ của `AdamW` giúp ổn định hoá bước cập nhật — tuy nhiên `AdamW` và gradient clipping làm biến đổi hướng cập nhật thực tế so với SGD thuần không chệch.
3. **Suy luận (Inference) không phát sinh chi phí phụ:**  
   Vì toàn bộ thay đổi nằm gọn trong trọng số `LoRALinear` gắn vào các lớp attention của MMDiT (không có sidecar và không cần reward model lúc sinh ảnh), chi phí suy luận của ReCT-Flow hoàn toàn tương đương `base` SD3.5-Medium (và có thể gộp trực tiếp trọng số LoRA vào trọng số gốc với độ trễ bổ sung bằng $0$).
