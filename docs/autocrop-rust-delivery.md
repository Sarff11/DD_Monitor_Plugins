# `match_sync` 自动框选 Rust 重构交付说明

- 分支：`feat/autocrop-rust`（基于 `f9fc5ea`）
- 最终方案：**A2 优化版**（Rust PyO3 `abi3-py311` 计算核心 + Python/OpenCV 保留 YuNet 与 `cv2.resize`）
- 相关提交：`b05ba03`（基线基准）、`5dfb5a1`/`e9755b3`/`46fc837`（Phase 1 小样与 CI）、`421e8ec`（Phase 2 优化版 A2 crate 与构建脚本）、`394fef0`（Python 封装回退与打包守卫）

---

## 1. 方案选择与结论（A2 vs A1 `tract-onnx` / `ort`）

Phase 1 在同一台机器（Python 3.11.5 / OpenCV 4.11.0 / NumPy 2.4.6 / `cv2.getNumThreads()=20`）上完成了 **A2（Rust 计算核心 + OpenCV YuNet）** 与 **A1-tract（纯 Rust `tract-onnx 0.23.12` 推理）** 的云端编译实测（CI run [`53275847551`](https://github.com/Sarff11/DD_Monitor_Plugins/actions/runs/53275847551)），对比宿主自带模型 `face_detection_yunet_2023mar.onnx`（232,589 B，opset 11，106 节点）：

### 1.1 YuNet 推理层对比（24 帧真实 960×540 / 裁剪 320×180 × 3 轮热身）

| 输入 / 阈值 | 命中一致 | 框数 (cv/tr) | IoU min / p50 / max | 最大 xywh 差 | OpenCV p50 (CPU%) | `tract` p50 (CPU%) | 耗时倍率 |
| --- | :---: | :---: | --- | ---: | ---: | ---: | ---: |
| `320×180` / 0.50 | 24/24 | 31/31 | 0.9999988 / 0.9999996 / 1.0 | 4.6e-5 px | **2.57 ms** (605.6%) | 7.95 ms (100.1%) | **3.09× 更慢** |
| `320×180` / 0.68 | 24/24 | 25/25 | 0.9999993 / 0.9999997 / 1.0 | 4.6e-5 px | **2.59 ms** (746.9%) | 7.98 ms (96.9%) | **3.08× 更慢** |
| `960×540` / 0.68 | 24/24 | 51/51 | 0.9999941 / 0.9999998 / 1.0 | 6.1e-5 px | **26.49 ms** (230.8%) | 84.52 ms (98.1%) | **3.19× 更慢** |

*`tract` 首次加载 `yunet_load=1.91 ms`，但每个对齐 32 的新输入尺寸首次调用需编译执行计划（`320×180`: 203.24 ms，`960×540`: 129.03 ms）。*

### 1.2 端到端小样与体积决策矩阵

| 方案 | `inset_only=True` p50 / mean / p95 | `inset_only=False` p50 / mean / p95 | `.pyd` 原始 / ZIP-9 | 结论 |
| --- | ---: | ---: | ---: | --- |
| Phase 1 基线（冷会话参考） | 51.40 / 58.30 / 93.36 ms | 109.12 / 113.01 / 154.93 ms | — | 初始基线 |
| Phase 1 同跑 Python | 37.69 / 43.31 / 69.82 ms | 101.40 / 98.28 / 114.10 ms | — | 对照基线 |
| A2 小样（未优化） | 19.35 / 26.40 / 53.42 ms | 93.11 / 93.96 / 116.09 ms | 255 KB / 120 KB | 验证可行 |
| A1 `tract-onnx` | 27.08 / 45.35 / 106.22 ms | 274.15 / 276.58 / 303.97 ms (**2.70× 更慢**) | **25.06 MB / 7.91 MB** (66×) | **放弃** |
| A1 `ort`（未构建） | 宿主无 `onnxruntime.dll`，`320×180` OpenCV 已仅 2.57 ms | 不改算法下难以压到 32 ms | 需额外分发 ~15–30 MB DLL，破坏 `_model` mock | **放弃** |
| **A2 优化版（最终交付）** | **11.64 / 18.29 / 44.66 ms（3.42×，29.3% Py）** | **76.19 / 77.81 / 87.17 ms（1.27×，79.0% Py）** | **351.7 KB / 164.2 KB** | **采用** |

**选择 A2 的核心理由：**
1. `inset_only=True` 是斗鱼 `6657`/`6979222`（玩机器）的实际生产路径，优化后 `p50` 达 Python 的 **29.3%（3.42×）**，稳过任务书 `≤ 1/3` 验收线。
2. `tract-onnx` 虽然数值近乎无损，但单线程比 OpenCV AVX2 DNN 慢 3.1–3.2×，体积膨胀 66×，且新尺寸计划编译会拖高 mean/p95。
3. 宿主 `DDMonitorCE v1.1.6` 已内置 OpenCV 4.11 与 `face_detection_yunet_2023mar.onnx`（无 `onnxruntime.dll`），A2 零额外动态库依赖，且完整保留 `autocrop` 的全部 monkeypatch 测试接口（`_face_clusters`/`_faces`/`_model`/`_cascades`/`_load_yunet`/`cv2`），`viewer.py` 零改动。

---

## 2. Rust / Python 边界与核心优化

Rust 扩展 `plugins/match_sync/_autocrop_rs.pyd` 暴露 15 个无状态 `Send+Sync` 函数（均基于 PEP 3118 `PyBuffer` 零拷贝读取连续 2D `uint8`/`float32`，非连续输入自动回退读取，重计算内释放 GIL `py.detach`）：

1. 几何与聚类：`clamp`、`overlap`、`nearby`、`merge_boxes`、`seed`、`widen`
2. 内嵌窗口检测（`inset_only=True` 主路径）：`edge_windows`、`inset_edge_windows`（融合 `f32` 均值 + 正/转置 `edge_windows`，消除 Python `_prepare` + `np.mean`）、`inset_region_check`、`region_mean_f32`
3. 通用路径与精修（`inset_only=False` 主路径）：`border_score`、`stillness`、`snap`、`camera_edges`、`select_general_crop`（融合 `motion`、候选打分、`widen`、`snap`、`camera_edges`、`clamp`，消除 1,692 次 Py↔NumPy 调用）

关键性能优化：`edge_windows` 先计算行缝隙与 `profile`，**仅对 ≤40 个峰值行** 计算前缀和 `sums`/`horizontal`/`beyond`/`mirrored`（减少 13–24× 无效计算），微基准（5×24 真实 960×540）从 Python `32.79 ms` 降至 **`5.51 ms`（5.95×）**。

Python 侧保留：`_load_yunet`、`_yunet`、`_cascades`、`available`、`_faces`（跳过已是 `uint8` 时的多余拷贝）、`cv2.resize`（`INTER_CUBIC`/`INTER_AREA`，避免 1-LSB 差异翻转 YuNet）、`_detector_lock`、`stable_change`（保持 `pending` 对象身份）、以及顶层流程编排。

---

## 3. 配对基准测试结果（最终版）

命令：`py -3.11 tests\bench_match_sync_autocrop.py --backend both --runs 5 --json-out work\final_bench.json`

环境：Python 3.11.5、OpenCV 4.11.0、NumPy 2.4.6、psutil 启用；样本：12 段 `.mp4` 实拍（每段 2 组 × 3 帧 960×540 `uint8`，共 24 真实批次）+ 7 合成批次（方窗、4:3、16:9、纯色无脸、锚点命中、参考帧同画面、通用摄像头框）；同一进程内交替切换 `autocrop._rs` 执行 5 轮热身配对测量，消除热漂移。

### 3.1 延迟分布与加速比（无埋点墙上时间，ms）

| 模式 | 范围 | n | Python p50 / mean / p95 (min–max) | Rust p50 / mean / p95 (min–max) | p50 加速比 (占比) | mean 加速比 (占比) | 命中 / 一致性 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`inset_only=True`** | **Real** | 120 | **39.75** / 46.72 / 76.02 (34.76–103.93) | **11.64** / 18.29 / 44.66 (9.12–46.17) | **3.42× (29.3% ✅)** | 2.55× (39.1%) | 21/24，**31/31 一致** |
| `inset_only=True` | Synth | 35 | 26.75 / 28.83 / 36.19 (25.27–36.79) | 1.92 / 3.85 / 9.84 (1.68–10.84) | 13.93× (7.2%) | 7.49× (13.4%) | 1/7（锚点命中） |
| `inset_only=True` | All | 155 | 38.16 / 42.68 / 73.66 (25.27–103.93) | 11.13 / 15.03 / 42.94 (1.68–46.17) | **3.43× (29.2% ✅)** | 2.84× (35.2%) | 22/31，max diff **0.0** |
| **`inset_only=False`** | **Real** | 120 | **96.48** / 96.70 / 118.33 (73.23–143.86) | **76.19** / 77.81 / 87.17 (70.40–97.93) | **1.27× (79.0%)** | 1.24× (80.5%) | 18/24，**31/31 一致** |
| `inset_only=False` | Synth | 35 | 81.19 / 81.21 / 86.02 (75.59–86.52) | 79.35 / 78.89 / 83.03 (71.29–85.31) | 1.02× (97.7%) | 1.03× (97.1%) | 0/7（合成图无人脸） |
| `inset_only=False` | All | 155 | 92.59 / 93.20 / 117.83 (73.23–143.86) | 77.42 / 78.06 / 85.95 (70.40–97.93) | 1.20× (83.6%) | 1.19× (83.8%) | 18/31，max diff **0.0** |

### 3.2 CPU、内存与堆分配

| 模式 | 后端 | CPU% (real / all) | CPU-ms/detect (real / all) | RSS 变化 (MiB) | PeakWSet (MiB) | `tracemalloc` 峰值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `inset_only=True` | Python | 164.7% / 155.7% | 76.95 / 66.43 | 105.0 → 101.6 | 295.8 | 18,226.5 KiB |
| `inset_only=True` | **Rust** | 274.8% / 267.6% | **50.26 (-34.7%) / 40.22 (-39.5%)** | 105.0 → 101.6 | 295.8 | **309.6 KiB (58.9× 更低)** |
| `inset_only=False` | Python | 239.7% / 247.8% | 231.77 / 230.95 | 127.7 → 128.5 | 295.8 | 16,344.4 KiB |
| `inset_only=False` | **Rust** | 272.6% / 280.1% | **212.11 (-8.5%) / 218.65 (-5.3%)** | 127.7 → 128.5 | 295.8 | **1,524.9 KiB (10.7× 更低)** |

*说明：① `PeakWSet=295.8 MiB` 在基准开始前的 `.mp4` 解码阶段已达到，检测期间稳态 RSS 基本不变。② **瞬时 `CPU%`（`process_time / wall_time`）升高的原因**：单线程 Python 阶段被大幅压缩后，多线程 OpenCV DNN YuNet（`cv2.getNumThreads()=20`）占总墙上时间的比重上升（`inset_only=True` 从 28.7% 升至 66.3%），但**单次检测实际消耗的总 CPU 时间显著下降（`inset_only=True` 降 34.7% / 39.5%，`inset_only=False` 降 8.5%）**，并发线程峰值未增加。*

### 3.3 函数级独占耗时拆解（真实批次 n=72）

| 类别 | `inset_only=True` Py (3293.2 ms) | `inset_only=True` Rs (1349.9 ms) | `inset_only=False` Py (7015.2 ms) | `inset_only=False` Rs (6493.4 ms) |
| --- | ---: | ---: | ---: | ---: |
| 纯计算（含 Rust 调用） | 69.9% (2302.4 ms) | **30.5% (411.5 ms; Rust 28.2%/380.7 ms)** | 21.9% (1533.3 ms) | **3.6% (231.8 ms; Rust 2.4%/156.2 ms)** |
| YuNet (`yunet_detect`+`setInputSize`) | 28.7% (943.9 ms) | **66.3% (895.2 ms)** | 77.1% (5408.4 ms) | **94.7% (6147.2 ms)** |
| `cv2.cvtColor` | 0.3% (10.5 ms) | 0.6% (8.1 ms) | 1.0% (73.6 ms) | 1.8% (114.4 ms) |
| `cv2.resize` | 1.1% (36.3 ms) | 2.6% (35.1 ms) | 0.0% (0.0 ms) | 0.0% (0.0 ms) |

**关于 `inset_only=False` 的 Amdahl 下限说明**：每批 3 帧都必须执行 3 次全分辨率 `960×540` YuNet 推理（216 次 / 72 批 ≈ 28.4 ms/次，合计 **85.3 ms/批，占 Rust 总耗时 94.7%**）。在不改变算法（禁止下采样/抽帧）的前提下，非 YuNet 计算已压缩到 3.6%（6.6×），理论极限仅 ~1.29×，因此 `inset_only=False` 无法靠纯计算加速达到 `≤ 1/3`。

---

## 4. 等价性、稳定性与回退验证

| 测试项 | 命令 / 范围 | 结果 |
| --- | --- | --- |
| 原有回归测试（Rust 开启） | `py -3.11 tests\check_match_sync_autocrop.py` | **22/22 OK（0.384 s）**，零警告 |
| 原有回归测试（Python 回退） | `AUTOCROP._rs = None` | **22/22 OK（0.776 s）** |
| 入口测试 | `py -3.11 tests\check_match_sync_entry.py` | **PASS**（Rust 与无 `.pyd` 回退双模式） |
| 等价性 + 稳定性 + 回退套件 | `py -3.11 tests\check_match_sync_autocrop_equiv.py -v` | **9/9 OK（13.430 s）** |
| 12 段实拍等价性（24 批 × 双模式） | 宿主 YuNet，真实 960×540 帧 | `inset` **21/24**、`general` **18/24**，命中 100% 一致 |
| 100 对对比最大偏差 | 全部 15 个 Rust 函数 + 合成/退化/边界/实拍 | **`max_rect_diff=0.00000000`、`max_conf_diff=0.00000000`**（远低于 0.005 / 0.01 容差） |
| 1000 次连续调用稳定性 | 交替 `inset_only=True`/`False`（真实调用路径，预热 40 轮后采样） | **RSS `132.5 → 132.6 MiB`（`+0.08 MiB`）**，零崩溃、零泄漏 |
| 4 线程并发压测 | 4 线程 × 50 次混合 `inset_only=True/False` | **全部通过**（`sum(totals)=100`），无竞态或异常 |
| 删 `.pyd` 回退（临时目录 + 全新 ZIP） | 删除 `_autocrop_rs.pyd` 后子进程导入 `autocrop.py` | **`BACKEND="python"`、`_rs=None`、`_fallback_reason` 非空、`logging.warning` 输出 1 次、stdout 为空（无 `print` 刷屏）**，输出与参考一致 |

*排查记录：编写 1000 次压测初版时曾使用 `mock.patch.object(..., side_effect=...)`，导致 `MagicMock.call_args_list` 保留所有传入 ndarray（造成 +44.89 MiB 测试框架内存假象；改用 `new=` 后测得 Rust `+0.08 MiB`、纯 `rs_inset` `+0.2 MiB` / `tm=+1.7 KiB`，确认 Rust 与封装层均无泄漏）。*

---

## 5. ABI3 打包、构建与回退触发条件

- **产物与体积**：`plugins/match_sync/_autocrop_rs.pyd`（Git 跟踪，由 CI run [`53277974506`](https://github.com/Sarff11/DD_Monitor_Plugins/actions/runs/53277974506) 构建，Windows 57 s + Linux 38 s 双绿）。
  - 原始大小：`351,744 B`（`343.5 KB`）
  - 独立 ZIP-9：`163,776 B`（`159.9 KB`）
  - 打包后 `dist/match_sync-2.0r11.zip`：`325,897 B`（`318.3 KB`，20 文件；内含 `_autocrop_rs.pyd` 压缩后 `164,190 B`）
- **PE 导入表与 ABI 兼容性**：仅导入 `python3.dll`（Limited API）、`KERNEL32.dll`、`ntdll.dll`、`api-ms-win-core-synch-l1-2-0.dll`、`VCRUNTIME140.dll`、`api-ms-win-crt-{string,math,runtime,heap}-l1-1-0.dll`，**不导入 `python311.dll` 或 `python312.dll`**。已在本地 Python 3.11.5（NumPy 2.4.6）和 CI Python 3.12.10（宿主使用 Python 3.12 + NumPy 2.5.3）双版本验证加载与 15 个函数冒烟测试。
- **命名与加载**：Windows 上必须命名为 `_autocrop_rs.pyd`（Python 3.11/3.12 均不识别 `.abi3.pyd`），使用 `ExtensionFileLoader("_autocrop_rs", str(path.resolve()))`（绝对路径兼容 Windows 加载器及 `spec_from_file_location` 合成包加载场景）。
- **构建脚本**：
  - 跨平台本地构建：`py -3.11 tools/build_autocrop_rust.py`（见 `crates/match_sync_autocrop/README.md`）。本机因 VS Build Tools 2022 卸载仅剩遥测残余，Windows 正式产物统一经 GitHub Actions `.github/workflows/build-autocrop-rust.yml` 产出。
  - `tools/build_plugins.py` 仅增加 3 行防呆校验（拒绝 `.pdb`/`.lib`/`.exp`/`.rs` 及 `target` 目录混入插件包），整体 `git ls-files` 打包结构不变，兼容 `check_packages.py` 逐字节校验。
- **回退触发条件**：`_autocrop_rs.pyd` 缺失、平台/架构不匹配、系统缺少 `VCRUNTIME140.dll`、导出符号/API 不齐，或 `ExtensionFileLoader` 抛出任意 `ImportError`/`OSError`/`Exception`。回退时：`autocrop.py` 设置 `_rs = None`、`BACKEND = "python"`、记录 `_fallback_reason`，**仅在模块加载时**打一条 `logging.warning(...)`；`plugin.py:on_load(context)` 若检测到 `_fallback_reason` 非空，追加输出一行 `context.log(...)`。绝不在 `detect()` 热路径刷屏。

---

## 6. 已知差异与现有代码历史 quirk（按要求原样保留、未擅自修改）

1. **任务书 §4 接口遗漏项**：仓库实际还对外暴露 `inset_background(frame, rect)`（被 `viewer.py` 调用）、`clamp`、`snap`、`MIN_WIDTH`/`MIN_HEIGHT`，且 `anchor` 参数实际是 `(saved_rect, float32_246_vec)` 元组而非单个矩形。
2. **任务书 §5 `numpy` crate 与 `abi3` 冲突**：`rust-numpy` 强绑定 NumPy C-API，无法跨 Python 3.11/3.12 复用单个 `.pyd`；因此采用 `pyo3` `abi3-py311` + PEP 3118 `PyBuffer`，既零拷贝又彻底解耦 NumPy 版本（2.4 / 2.5 通用）。
3. **两套 rect→pixel 取整规则**：`_region`/`inset_background`/`_inset_confidence` 使用 `[round(x*W) : round(x*W)+round(w*W)]`，`_camera_edges`/`_stillness`/`_border_score`/`snap` 使用 `[round(x*W) : round((x+w)*W)]`（偶有 ±1 px 差异）；Rust 侧全部使用银行家舍入 `f64::round_ties_even()` 严格对齐两者。
4. **`_edge_windows` 判定顺序细节**：`scores[min(first, last, inside) < 5] = 0` 在 `-= 0.4 * twins` 之前；`if score < 20: break` 在 `transpose=True` 的续线惩罚 `/(2*margin)`（即便边界钳制）与 `-= 15` 中心惩罚之前。Rust 原样保留。
5. **`_border_score` 与单测命名不一致**：`autocrop.py` 实际拒绝 `len(steps) < 2`，而测试 `test_the_border_score_needs_three_sides` 中的 `hugging` 框有 3 条内侧边且仅断言 `>= 0.0`。
6. **无效果的 `FACING_SLACK` 过滤**：`detect()` 中 `max(near, key=e[0])` 数学上等价于 `max(candidates, key=e[0])`，`FACING_SLACK=0.55` 实际不起筛选作用。
7. **死函数 `_edges(gray)`**：仓库内无调用方，为保持兼容性予以保留。
8. **`test_a_half_outside_face_gives_no_box`**：仅传入单帧 `[frame]`，在进入 `_face_clusters`/`_seed` 之前即被 `len(prepared) < 2` 提前返回。
9. **分支差异**：本地 `feature/match-sync-viewing`（`b6449d6`）在 `viewer.py` 中仅对 `douyu:6657`/`6979222` 启用自动框选；本次重构未修改 `viewer.py`，零合并冲突。
10. **文档内代码行数**：`plugins/match_sync/*.py` 合计 8,947 行（`autocrop.py` 662 行、`viewer.py` 4,352 行），与任务书 §1 一致。

---

## 7. 后续建议

1. **`inset_only=False` 算法级降采样（另开任务）**：当前 94.7% 耗时在 3 次 `960×540` 全帧 YuNet。若后续业务允许调整算法阈值，可评估先下采样到 `640×360`（或 `480×270`）跑 YuNet，或只对第 1/3 帧做初检并在第 2 帧 ROI 复核，预期可把 `inset_only=False` 降到 `25–35 ms`。
2. **宿主 `DDMonitorCE` 实机验证**：在正式 EXE（Python 3.12 + NumPy 2.5.3）内挂载更新后的 `match_sync-2.0r11.zip` 做一轮斗鱼实播 / 离线画中画回放验证，并确认升级卸载流程无残留 DLL 锁。
3. **拆解 `viewer.py`（4,352 行）**：可将自动框选状态机、画中画坐标映射与 UI 渲染拆分成独立模块，降低后续维护与上游同步冲突成本。
4. **修复历史小问题（另开 PR）**：补齐 `test_a_half_outside_face_gives_no_box` 双帧输入、复核 `FACING_SLACK` 意图以及 `_border_score` 侧边数量注释/命名一致性。
