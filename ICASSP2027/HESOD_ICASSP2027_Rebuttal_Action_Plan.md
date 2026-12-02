(9172, 20F9) Table 2 changes both the selector and its training objective. The UAVDT Very Tiny recall gain from 79.43% to 85.69% reflects the combined ESOD-to-Dual-Max change. Isolating the loss requires comparing BCE with and without the coverage term under the same Dual-Max architecture, head, and routing settings. A single high-scoring cell can drive the noisy-OR in Eq. (3) toward one. We will describe the objective as soft object inclusion and report actual patch coverage via BPR.

(9172, 20F9, 6597) HESOD retains ESOD’s AdaSlicer and changes how regions are scored and supervised before slicing. At a common threshold, max preserves candidates triggered by either semantic or gradient logits. Relative logit scale can affect which candidates pass. With the coverage loss in both configurations, Dual-Max achieved AP50 of 0.395/0.778 versus 0.371/0.772 for Dual-Concat on UAVDT/SeaPerson. ESOD is our primary matched baseline because it shares the backbone, slicer, and evaluation setup. We will scope our benchmark claims to the evaluated methods.

(6597, 20F9, 3089) On UAVDT, the AP50 gain over ESOD is modest (+0.9 percentage points), alongside a 3.66-point increase in total detection recall. Relative to Dual-Max, ISPP reduces parameters from 35.9M to 26.0M and increases throughput from 102.3 to 106.1 FPS, with Very Tiny recall decreasing from 85.69% to 80.76%. On the RTX 5090 at batch size one, full HESOD is slower than ESOD on both benchmarks (106.1/80.6 vs. 117.8/85.7 FPS on UAVDT/SeaPerson). We will describe ISPP as a parameter-efficient variant and report this trade-off explicitly.

We will use “gradient-derived high-frequency cues” for the Sobel/Laplacian-initialized spatial branch and address the remaining wording and presentation issues in the camera-ready version.

---

## Details

以下是作者内部修改清单。提交时复制上方的英文正文。

### Reviewer 6597

- 将 **spectral** 改为 **gradient-derived high-frequency cues**，说明支路在空间域使用 Sobel/Laplacian 初始化的可学习滤波核。
- 讲清 **max fusion** 保留任一支触发的候选 cell，以及 **coverage loss** 如何提供对象级训练监督。实证复用 9172 的 loss-only 对照和融合实验。
- 用 **Dual-Max → ISPP** 报压缩与召回取舍，用 **ESOD → HESOD** 报整套系统的吞吐差异。把部署措辞收紧为 **parameter-efficient**。若要解释 FPS 下降的原因，**补分段 profiling（P1）**，同时记录 patch 数与处理面积。

### Reviewer 9172

- **补 loss-only 实验（P0）**。Table 2 同时改了 selector 和 loss。固定 Dual-Max、detector head、训练协议和路由设置，只比较 BCE 与 BCE + coverage loss。先报 UAVDT 的 BPR、Very Tiny Recall、AP50 和路由开销，有配对结果再报 SeaPerson。定稿时可用实测差值替换正文的对照设计句。
- 将 **技术贡献** 定位为共享 AdaSlicer 下的早期候选打分与对象级监督。解释 max 在给定阈值时保留任一支触发的 cell。**补融合实验（P1）**，比较 max 与平均 logit 融合，检查两支分数尺度，并在相近路由预算下比较召回。
- 主表缺 **2025–2026 年同协议对照**。说明 ESOD 共享 backbone、AdaSlicer 和评估设置。有可运行且可对齐的实现时，**补一个近期基线（P2）**。论文结论限于已评估的方法。
- **补 Fig. 1 的部件级可视化（P2）**。同图展示 semantic、gradient 和 max 的候选 cell 与实际 patch，并用 P0 的两个 checkpoint 展示开关 loss 后的差异。

### Reviewer 20F9

- 明确和 **ESOD 及近期频率方法** 的区别。HESOD 改动的是 AdaSlicer 之前的路由决策。可用 SET 举例，说明其频率分析用于指导检测特征增强。
- 将支路描述为 **空间梯度滤波**。**补滤波对照（P1）**，优先对比同宽的冻结 Sobel/Laplacian bank 和现有可学习 bank，再补固定 Sobel、固定 Laplacian 与简单高通。
- 将 **multi-cell coverage** 改为 **object-level soft inclusion**。一个高分 cell 就能把 noisy-OR 推近 1，实际 patch 覆盖用 BPR 评估。实证复用 9172 的 P0 实验。
- 明写 **ISPP 的 UAVDT Very Tiny Recall 从 85.69% 降到 80.76%**。**补固定路由的 head 对照（P1）**，在相同 patch 和同等微调预算下比较原 head 与 ISPP，检查召回差异出现在路由后的哪个环节。

### Reviewer 3089

- 承认 **UAVDT 的 AP50 增幅较小**。将 +0.9 pp AP50、+3.66 pp 总检测召回和 +5.6 pp BPR 并列，直接用投稿稿件的表格数据。
- 把贡献写成对早期路由的一项具体改进。保留现有模块表，复用 P0 的 loss-only 对照补齐独立归因。
