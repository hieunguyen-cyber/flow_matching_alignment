# SD3.5: một method cho mỗi notebook Kaggle

Tách từ `Flow_Alignment_SD35_NATIVE_FULL.ipynb`, giữ format Python chạy trực tiếp
trong từng cell. Không cần tải repo, không có Base64, `exec`, `writefile` hoặc
import module dự án lúc chạy trên Kaggle. Notebook gốc được giữ nguyên.

## Các file

| Notebook | Công việc |
|---|---|
| `00_PREPARE_SHARED_CACHE.ipynb` | Chuẩn bị preference pairs, embedding CLIP-L/G + T5 và VAE cache dùng chung |
| `01_BASE.ipynb` | Base SD3.5, không train |
| `02_FLOW_DPO.ipynb` | Train/tái dùng checkpoint Flow-DPO → sinh ảnh → chấm |
| `03_FLOW_GRPO.ipynb` | Train/tái dùng checkpoint Flow-GRPO → sinh ảnh → chấm |
| `04_DGPO.ipynb` | Train/tái dùng checkpoint DGPO → sinh ảnh → chấm |
| `05_LINEAR_DPO.ipynb` | Train/tái dùng checkpoint Linear-DPO (EMA ref) → sinh ảnh → chấm |
| `06_PNAPO.ipynb` | Off-policy noise-tracked self-play + train PNAPO → sinh ảnh → chấm |
| `07_PFM.ipynb` | Train mạng latent flow PFM (giữ nguyên SD3.5) → sinh ảnh + refine → chấm |
| `08_RECT_FLOW.ipynb` | Train/tái dùng checkpoint ReCT-Flow (method chính) → sinh ảnh → chấm |
| `09_PC_DIFFUSION.ipynb` | Train Preference Classifier (reference-free) → guided sampling → chấm |
| `10_FLOWCHEF.ipynb` | Training-free FlowChef vector-field steering → sinh ảnh → chấm |
| `11_FK_FLOW.ipynb` | Training-free Feynman-Kac-Flow SMC particle steering → sinh ảnh → chấm |
| `12_OGFM.ipynb` | Training-free OGFM covariance-weighted flow guidance → sinh ảnh → chấm |
| `13_STEERING_FIELD.ipynb` | Training-free Steering Fields adaptive attract-repel velocity → sinh ảnh → chấm |
| `14_ALIGNFLOW.ipynb` | Stage 1 SDOT dual weights + Stage 2 OT-coupled FM LoRA → sinh ảnh → chấm |
| `15_FMRG.ipynb` | Flow Map LoRA self-distillation + FMRG deterministic OC guidance → sinh ảnh → chấm |
| `16_MFM.ipynb` | Meta Flow Maps GLASS + Doob h-transform LoRA & steering → sinh ảnh → chấm |
| `17_COMPARE_ALL_METHODS.ipynb` | Gộp 16 output, kiểm tra đầy đủ và bootstrap so sánh; chạy CPU |

Các notebook method chạy độc lập với nhau sau khi có cache chung. Thứ tự không bắt buộc. Mỗi notebook chỉ chứa trainer của method đó và các dependency cần dùng.

## Dùng ngay output của lần chạy đang có

1. **Giữ toàn bộ output `sd35_native_full_v1` của lần chạy cũ trước khi kết thúc
   session.** Cần cả `protocol.json`, `text_embeddings/`, `token_audit.json`,
   preference cache, `online_prompts.json`, `seed_2026/checkpoints/` và
   `seed_2026/images/` có receipt. Chỉ giữ ảnh PNG sẽ không đủ để tiếp tục an toàn.
2. Gắn output đó bằng **Add Input** vào notebook method muốn chạy.
3. Trong cell setup, điền đúng đường dẫn thư mục **chứa `protocol.json`**:

   ```python
   INPUT_RUN_ROOTS = [
       '/kaggle/input/ten-output-da-luu/sd35_native_full_v1',
   ]
   RUN_STAGE = 'all'
   ```

   Tên mount thực tế do Kaggle cung cấp; thay ví dụ bằng đường dẫn đang có.
4. Chọn **GPU T4×2**, bật Internet nếu còn cần tải weights/dependencies, nhập
   `HF_TOKEN` nếu cần, rồi chạy các cell theo thứ tự.
5. Notebook chỉ sao chép phần dùng chung và artifact của method được chọn vào
   `/kaggle/working/sd35_native_full_v1`. Nó kiểm tra protocol và hash. Nếu
   checkpoint hoàn thành đã có thì bỏ qua train; ảnh có receipt hợp lệ được bỏ
   qua; chỉ sinh phần còn thiếu. Ảnh bị gián đoạn chưa có receipt được giữ riêng
   trong `incomplete_samples/` và sinh lại.

Nếu output cũ đầy đủ cache thì **không cần chạy lại notebook 00**. Protocol khác
sẽ bị từ chối, thay vì tự gộp checkpoint của thí nghiệm khác.

Giữ nguyên `RUN_ROOT` mặc định. Các checkpoint/receipt bản cũ chứa đường dẫn
tuyệt đối trong thư mục này; giữ đường dẫn còn bảo toàn hash của generation
manifest mà score cũ tham chiếu.

## Bắt đầu một thí nghiệm mới

1. Chạy `00_PREPARE_SHARED_CACHE.ipynb` trên T4×2; `INPUT_RUN_ROOTS=[]`.
2. Lưu output. Gắn cùng output này vào từng notebook 01–08 và điền
   `INPUT_RUN_ROOTS` như trên. `AUTO_PREPARE=False` mặc định ở notebook method
   giúp tránh vô tình tốn session để tạo lại cache. Có thể đổi thành `True` nếu
   chủ động muốn notebook tự chuẩn bị từ đầu.
3. Chạy từng method trong session riêng; lưu toàn bộ output của mỗi notebook.
4. Gắn output đầy đủ của cả 8 method vào notebook 09, điền cả 8 run root trong
   `INPUT_RUN_ROOTS`, rồi chạy. Notebook 09 không cần GPU hoặc HF key.

## Giới hạn 42.000 giây/session

Mặc định `SESSION_BUDGET_SECONDS=36000` được tính từ cell setup; đây là **giới
hạn mềm** để còn thời gian giữ output. Nó kiểm tra thời gian giữa hai ảnh và
trước các stage. Không có cam kết cắt chính xác ở giây 36.000, không ngắt một
ảnh đang chạy và không checkpoint optimizer giữa một lần train.

Với tốc độ bạn đo khoảng 12,36 giây/ảnh, 800 ảnh mất khoảng 2 giờ 45 phút riêng
phần sinh ảnh. Method khác, đặc biệt SR-R1, có thể chậm hơn. Tách method giúp
giảm khối lượng nhưng không bảo đảm mọi method hoàn tất trong một session.

Nếu muốn chia chủ động:

```python
RUN_STAGE = 'train'       # Một session chỉ train method được chọn.
RUN_STAGE = 'generate'    # Session khác chỉ sinh ảnh; cần checkpoint hoàn thành.
RUN_STAGE = 'score'       # Session riêng chấm 800 ảnh; không nạp text/pair cache.
```

Chỉ chọn **một** giá trị `RUN_STAGE` trong mỗi session. Có thể giới hạn sinh ảnh:

```python
MAX_NEW_IMAGES = 200      # Sinh tối đa 200 ảnh mới rồi giữ output.
IMAGE_SEED_FILTER = [42] # Hoặc chỉ làm seed ảnh 42 trong session này.
PROMPT_SLICE = (0, 50)   # Hoặc một dải prompt; None ở cuối nghĩa là đến hết.
```

Ở session kế tiếp, gắn **output mới nhất của cùng method**, đồng thời cache
chung nếu cần, vào `INPUT_RUN_ROOTS`. Đặt lại giới hạn phù hợp. Nếu chỉ dùng
`MAX_NEW_IMAGES=200`, có thể giữ nguyên cấu hình này: mỗi lần sẽ bỏ qua ảnh đã
xong và sinh 200 ảnh tiếp theo.

Các tùy chọn trên chỉ phân công công việc, **không giảm bộ đánh giá**. Mỗi
method vẫn cần đủ 200 prompt × 4 image seed = **800 ảnh**. Chỉ khi đủ 800 receipt
đúng danh tính và hash mới xuất full generation manifest và chấm điểm. Trạng
thái thiếu được ghi trong `generation_progress.json`.

Scoring được hoãn nếu chưa đủ ảnh hoặc còn dưới `SCORE_RESERVE_SECONDS=3600`.
Training có launch guard `TRAIN_RESERVE_SECONDS=9000`, không phải dự báo thời
gian train. Training dở chưa có manifest hoàn thành vẫn bị từ chối như bản gốc;
không giả lập resume optimizer. Output đang train dở cần giữ riêng trước khi
chủ động bắt đầu lại.

## Phạm vi kết quả giữ nguyên

- 200 test prompt, 4 image seed; **12.800 ảnh cho 16 method/một training seed**.
- Mặc định một training seed: `[2026]`. Muốn hoàn tất 3 seed nghiên cứu, lần lượt
  chọn `[2027]`, `[2028]` ở cell protocol và thực hiện các notebook tương ứng;
  toàn bộ mục tiêu là 38.400 ảnh. Notebook tổng hợp báo cáo từng training seed
  riêng theo cách bản gốc, không coi image seed là training seed độc lập.
- Giữ nguyên train budgets, solver, CFG, resolution, reward, CLIP-L/G + T5,
  token audit, evaluator và prompt-level bootstrap.
- Warning CLIP 77 token vẫn có thể xuất hiện. Không thay prompt hoặc mở rộng
  CLIP context. T5 giữ tối đa 512 token như bản gốc.
- `SOURCE_SHA256` giữ hash thuật toán/protocol gốc để tái sử dụng artifact;
  session mới ghi thêm hash code tách và versions ở `sessions/`.

## Kiểm tra

`VALIDATION.md` ghi các kiểm tra đã chạy. Chạy cell CPU thành công và small-model
fixtures không thay thế phép đo GPU T4×2; chưa benchmark thời lượng thực tế của
các notebook tách. Không cần chạy lại các test nội bộ này trên Kaggle để sử dụng.
