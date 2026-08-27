# 相关工作：《Language Modeling Is Compression》的拓展研究

本文献综述按**本项目三个任务**分组整理后续与拓展工作，说明每篇对本课题的具体用途。

**基础论文**：Delétang 等，*Language Modeling Is Compression*，ICLR 2024
（[arXiv:2309.10668](https://arxiv.org/abs/2309.10668)）。

**核实状态**：✅ = 已阅读摘要、作者与年份均已确认；
○ = 仅来自检索结果，文献信息**尚未核实**，引用前请自行确认。

> 论文标题保留英文原文以便检索；BibTeX 段落亦保持原样。

---

## A. 方法学后继：把 LLM 变成实用压缩器

*支撑 Deliverable 1（工具包）与任务 1（基准测试）。*

| | 论文 | 年份 | 对本项目的意义 |
|---|---|---|---|
| ✅ | [LLMZip: Lossless Text Compression using Large Language Models](https://arxiv.org/abs/2306.04050) | 2023 | 比 Delétang 早约三个月。它压缩的是 **token rank**（用常规压缩器），而非直接对概率做算术编码——是一条**技术路线截然不同**的方案，值得在 related work 中对比。同时用 LLaMA-7B 给出了英语熵的新渐近上界。 |
| ✅ | [FineZip: Pushing the Limits of LLMs for Practical Lossless Text Compression](https://arxiv.org/abs/2409.17141) | 2024 | **对本项目已知限制最直接有用的一篇。** 正面解决"LLM 压缩慢到不可用"的问题：压缩 10MB，LLMZip 需 9.5 天，FineZip 约 4 小时（54× 提速），手段是 online memorization + dynamic context。直接对应本仓库 O(n²) 解码的限制。 |
| ✅ | [Lossless data compression by large models (LMCompress)](https://arxiv.org/abs/2407.07723) · [Nature MI](https://www.nature.com/articles/s42256-025-01033-7) | 2025 | 影响力最大的后继工作。主张"理解即压缩"：图像压缩率达 JPEG-XL 的两倍、音频达 FLAC 两倍、视频达 H.264 两倍、文本达 bz2 四倍，主要手段是**领域专门化微调**（LLaMA3-8B + LoRA）。基本属于必引文献。 |

> **定位提示。** LMCompress 已经把"领域微调 + 压缩"这条路做得很充分。本项目的差异化定位应当守住
> **"单张消费级 GPU + 全开源权重的可复现评估框架"**，而不是去比压缩率的绝对值。

## B. 把压缩当作**评估指标**

*支撑 Deliverable 4 的 "best practices for compression-based model assessment"
——与本项目自身立意最贴合的一组。*

| | 论文 | 年份 | 对本项目的意义 |
|---|---|---|---|
| ✅ | [Compression Represents Intelligence Linearly](https://arxiv.org/abs/2404.09937) · [代码](https://github.com/hkust-nlp/llm-compression-intelligence) | COLM 2024 | 30 个开源 LLM × 12 个 benchmark：下游能力与压缩效率的 Pearson 相关系数约 **−0.95**，接近线性。这是"压缩率是有效的无监督模型评估指标"这一命题目前最强的实证依据。 |
| ✅ | [Evaluating Large Language Models for Generalization and Robustness via Data Compression](https://arxiv.org/abs/2402.00861) | 2024 | 按模型训练截止时间切分 2017–2023 的测试数据，用压缩率区分**真泛化**与**记忆 / 数据污染**。覆盖 14 个模型，横跨 Wikipedia、新闻、代码、arXiv 与多模态数据。为本项目提供了一个成本很低（仅需 encode path）、且原论文没有的**新实验维度**。 |

## C. Scaling law 与理论

*支撑任务 2（scaling law 分析）——补上本项目目前缺失的理论解释。*

| | 论文 | 年份 | 对本项目的意义 |
|---|---|---|---|
| ✅ | [Understanding LLM Behaviors via Compression: Data Generation, Knowledge Acquisition and Scaling Laws](https://arxiv.org/abs/2504.09597) | 2025 | 用 Kolmogorov 复杂度与 **two-part coding**（经由 Kolmogorov 结构函数）为压缩/预测等价性奠基，据此给出数据与模型两条 scaling law 的原理性解释，并延伸到知识获取动力学与幻觉现象。two-part coding 正是本项目一直在用的 adjusted rate 公式 `(compressed_bytes + 2·params) / raw_bytes` 的信息论本名。 |

> ⚠️ **检索陷阱。** 搜索 "compression scaling laws" 返回的绝大多数是**模型压缩**
> （量化 / 剪枝），例如
> [Compression Laws for Large Language Models](https://arxiv.org/abs/2504.04342)。
> 那与**用模型压缩数据**是同名不同事，不要混进 related work。

## D. Tokenization 作为预压缩

*支撑任务 3——尤其是本项目与原论文 Table 2 "reversal" 现象之间尚未解决的分歧。*

| | 论文 | 年份 | 对本项目的意义 |
|---|---|---|---|
| ○ | [Compute Optimal Tokenization](https://arxiv.org/html/2605.01188v1) | 2026 | 借助 Byte Latent Transformer 连续调节压缩率（平均 segment 长度），并把 scaling rule 重述为 **byte-per-parameter** 比值。"按字节而非按 token 归一化"这一视角，很可能正是解释我们未复现出 reversal 的框架。 |
| ○ | [Training LLMs over Neurally Compressed Text](https://arxiv.org/pdf/2404.03626) | 2024 | 反向命题：直接在压缩后的比特流上训练。是 tokenization-as-pre-compression 的逻辑终点，很适合写进 Future Work。 |
| ○ | [SuperBPE: Space Travel for Language Models](https://arxiv.org/pdf/2503.13423) | 2025 | 词表设计及其对序列长度 / bits-per-byte 的影响。 |
| ○ | [Length-MAX Tokenizer for Language Models](https://arxiv.org/html/2511.20849v1) | 2025 | 字节级架构（BLT）在更低推理 FLOPs 下达到 subword 模型的质量。 |
| ○ | [From Bytes to Ideas](https://arxiv.org/pdf/2506.14761) | 2025 | 直接在字节上建模，摆脱固定词表与庞大的 embedding 表。 |

## E. 模态拓展

*支撑任务 1——直接填补本项目的音频缺口（缺 FLAC baseline，且 LibriSpeech 只跑了一个模型规模）。*

| | 论文 | 年份 | 对本项目的意义 |
|---|---|---|---|
| ✅ | [Benchmarking Language Modeling for Lossless Compression of Full-Fidelity Audio](https://arxiv.org/pdf/2603.08683) | 2026 | 系统性的语言模型音频压缩基准，覆盖 LibriSpeech、LJ Speech、MUSDB18、BirdVox、Epidemic Sound。是 LibriSpeech 这条线现成可用的方法论参照。 |
| ○ | [LLMs for Lossless Image Compression: Next-Pixel Prediction in Language Space](https://arxiv.org/pdf/2411.12448) | 2024 | 图像侧的专门化方案；可与本项目的 ImageNet patch 结果对照。 |
| ○ | [LUMI: Tokenizer-Agnostic LLM-Based Lossless Image Compression](https://arxiv.org/pdf/2607.08221) | 2026 | 与 tokenizer 无关的图像压缩；横跨任务 1 与任务 3。 |

## F. Arithmetic coding 方法学：当前 SOTA

*本项目所用技术本身的方法学前沿。可拆成三条大致独立的轴：
(i) 概率模型、(ii) 概率 → 码字的接口、(iii) 系统层。
本项目目前位于轴 (i) 的 "zero-shot LLM" 与轴 (ii) 的 "直接算术编码"，
而轴 (ii) 的数值细节与整个轴 (iii) 基本未涉足——见文末提示。*

### F.1 同一问题、同一指标——优先读这两篇

| | 论文 | 年份 | 对本项目的意义 |
|---|---|---|---|
| ✅ | [Compression via Pre-trained Transformers: A Study on Byte-Level Multimodal Data](https://arxiv.org/abs/2410.05078) | 2024/25 | **原论文作者团队自己的官方后继工作**（Heurtel-Depeiges、Ruoss、Veness、Genewein）。在 165GB 字节序列（文本/图像/音频）上训练普通 transformer，在 1GB OOD 数据上测试：**仅数百万参数**的模型，在**计入参数开销之后**同时击败通用压缩器与领域专用压缩器（音频 0.49 vs FLAC 0.54）。这正是我们 Phase-2 逼近却始终未达到的 adjusted rate 交叉点——可直接作为该实验的参照设计。此外还发现多模态训练可行，但对未见模态的 zero-shot 迁移仍然很弱。 |
| ✅ | [Revisiting Data Compression with Language Modeling](https://arxiv.org/abs/2601.02875) | 2026 | Chen-Han Tsai。**在 enwik9 上取得 ≈18% 的 adjusted 压缩率新 SOTA，且无需任何额外训练**；并系统研究了*训练后量化*对压缩的影响——HQQ（免校准）比 GPTQ 更好地保留预测能力，3-bit HQQ 正是达到 18% 的配置。这直接回答了我们 `README.md` 中记录的"4-bit 量化 vs 论文 fp16/bf16"这条限制：量化不只是保真度的损失，它通过压缩参数项**改善** adjusted rate。该文还覆盖非英语文本、代码与原始字节流。 |

### F.2 编码层本身

| | 论文 / 系统 | 年份 | 对本项目的意义 |
|---|---|---|---|
| ✅ | [Nacrith: Neural Lossless Compression via Ensemble Context Modeling and High-Precision CDF Coding](https://arxiv.org/abs/2602.19626) | 2026 | 135M 参数 transformer + 集成预测器 + 算术编码：**enwik8 上 0.9389 bpb**，比 ts_zip（约 1.11）好 15%，比 FineZip（1.024）好 8%。其核心机制不在模型而在编码器：把 CDF 精度从 2¹⁶ 提高到 2²⁴，**消除了大词表下最小概率下限（min-probability floor）造成的约 75% 量化开销**。这一点正打在 `coding/quantize.py` 上——我们的 `total` 是按 `vocab_size` 定的，按此文说法这个选择正在白白浪费比特。 |
| ○ | [NNCP v2: Lossless Data Compression with Transformer](https://bellard.org/nncp/nncp_v2.1.pdf) · [项目主页](https://bellard.org/nncp/) | 2021 | Bellard。长期占据 enwik9 SOTA；C + LibNC 实现，predictor 可选 transformer 或 LSTM，在压缩过程中在线训练（属"adaptive"类）。虽非学术论文，但是所有人报数时的对照基准，应作为 baseline 一行列出。 |
| ○ | [ts_zip](https://bellard.org/ts_zip/) | 2023 | Bellard。RWKV-169M + 8-bit 量化 + 算术编码，enwik8 约 1.11 bpb。是现存系统中与本项目所建之物最接近的一个，只是模型规模小得多。 |
| ○ | [Asymmetric numeral systems (ANS/rANS)](https://arxiv.org/pdf/1311.2540) | 2013 | Duda。算术编码的替代方案：接近 Huffman 的速度、接近算术编码的压缩率，且可并行为多路流。值得用一段说明本项目为何仍选择 AC——或做一个小实验替换编码器。 |

### F.3 系统 / 吞吐

| | 论文 | 年份 | 对本项目的意义 |
|---|---|---|---|
| ○ | [Waiting to Decompress: The Economics of LLM-Based Compression](https://www.vldb.org/cidrdb/papers/2026/p34-kipf.pdf) | CIDR 2026 | 从数据库系统角度论证实用性：算术编码才是 CPU 瓶颈，因此应把它**从 GPU 推理循环中解耦**，并跨 chunk 批量并行做 token 预测，使 GPU 不空转。是我们 O(n²) 解码限制在系统层面的对应工作。*（文献信息未核实——PDF 未能正常解析。）* |
| ○ | [L3TC: Leveraging RWKV for Learned Lossless Low-Complexity Text Compression](https://arxiv.org/pdf/2412.16642) | 2024 | 为实际吞吐而刻意选择低复杂度 predictor。 |
| ○ | [StateSMix: Online Lossless Compression via Mamba State Space Models and Sparse N-gram Context Mixing](https://arxiv.org/html/2605.02904) | 2026 | SSM predictor + 经典 context mixing；属分类法中的 "adaptive / online" 分支。 |
| ○ | [AlphaZip: Neural Network-Enhanced Lossless Text Compression](https://arxiv.org/pdf/2409.15046) | 2024 | rank 预测 + 常规编码器，属 LLMZip 一脉。 |
| ○ | [Diffuse to Compress: Leveraging Diffusion LMs for Lossless Compression](https://arxiv.org/html/2608.11249) | 2026 | 用非自回归 predictor 驱动无损编码器——轴 (i) 上一个真正不同的选择。 |

### F.4 基准与综述

| | 论文 | 年份 | 对本项目的意义 |
|---|---|---|---|
| ○ | [A survey and benchmark evaluation for neural-network-based lossless universal compressors toward multi-source data](https://link.springer.com/content/pdf/10.1007/s11704-024-40300-5.pdf) | FCS 2025 | 17 个 SOTA 压缩器 × 28 个数据集 × 19 项统一指标，耗时 4600+ CPU/GPU 小时（即 **NNLCB** 基准）。其三分类法——*static pre-training* / *adaptive* / *semi-adaptive*——是给本项目定位最清晰的框架（我们明确属于 "static pre-training"），其指标体系也可直接作为我们报数的模板。 |
| ○ | [Lossless Compression: A New Benchmark for Time Series Model Evaluation](https://arxiv.org/pdf/2509.21002) | 2025 | 与 B 节相同的"压缩即评估"论证，移植到时间序列领域。 |

> **低成本贡献点在哪。** Nacrith 的发现——大词表下的最小概率下限浪费了编码器约 75%
> 的量化预算，且只需提高 CDF 精度即可修复——在本仓库的 `coding/quantize.py`
> 中是**可直接测量的**，不需要重新训练、也不需要新数据。扫描 `total` /
> CDF 精度并报告对应的 bits-per-byte，就是一个规模小、自足、且确有新意的结果，
> 可以直接叠加在现有工具包之上。

---

## 阅读优先级

| 阅读 | 补上的缺口 |
|---|---|
| **Compression via Pre-trained Transformers**（F.1） | 任务 2 未达到的 adjusted rate 交叉点——原论文作者已经做了我们正在逼近的那个实验 |
| **Revisiting Data Compression with Language Modeling**（F.1） | `README.md` 里的 4-bit 量化限制，以及当前 adjusted rate 的 SOTA 对照数字 |
| Compression Represents Intelligence Linearly（B） | Deliverable 4 的立论基础——为什么压缩率是有效的评估指标 |
| Understanding LLM Behaviors via Compression（C） | 任务 2 缺失的理论（two-part coding ↔ adjusted rate） |
| Nacrith（F.2） | 编码器自身的数值问题——`coding/quantize.py` 中一个低成本、可测量的贡献点 |
| FineZip（A） | `README.md` 中记录的 O(n²) 解码限制 |
| Evaluating LLMs via Data Compression（B） | 一个低成本的新实验维度（泛化 vs. 数据污染） |

---

## BibTeX

标注 `% UNVERIFIED` 的条目仅来自检索结果；投稿前请确认作者、发表venue与年份。

```bibtex
@inproceedings{deletang2024language,
  title     = {Language Modeling Is Compression},
  author    = {Del{\'e}tang, Gr{\'e}goire and Ruoss, Anian and Duquenne,
               Paul-Ambroise and Catt, Elliot and Genewein, Tim and Mattern,
               Christopher and Grau-Moya, Jordi and Wenliang, Li Kevin and
               Aitchison, Matthew and Orseau, Laurent and Hutter, Marcus and
               Veness, Joel},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  eprint    = {2309.10668},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}

@article{valmeekam2023llmzip,
  title   = {{LLMZip}: Lossless Text Compression using Large Language Models},
  author  = {Valmeekam, Chandra Shekhara Kaushik and Narayanan, Krishna and
             Kalathil, Dileep and Chamberland, Jean-Francois and
             Shakkottai, Srinivas},
  journal = {arXiv preprint arXiv:2306.04050},
  year    = {2023}
}

@article{mittu2024finezip,
  title   = {{FineZip}: Pushing the Limits of Large Language Models for
             Practical Lossless Text Compression},
  author  = {Mittu, Fazal and Bu, Yihuan and Gupta, Akshat and
             Devireddy, Ashok and Ozdarendeli, Alp Eren and Singh, Anant and
             Anumanchipalli, Gopala},
  journal = {arXiv preprint arXiv:2409.17141},
  year    = {2024}
}

@article{li2025lmcompress,
  title   = {Lossless data compression by large models},
  author  = {Li, Ming and others},                      % UNVERIFIED 作者名单
  journal = {Nature Machine Intelligence},
  year    = {2025},
  doi     = {10.1038/s42256-025-01033-7},
  note    = {arXiv:2407.07723}
}

@inproceedings{huang2024compression,
  title     = {Compression Represents Intelligence Linearly},
  author    = {Huang, Yuzhen and Zhang, Jinghan and Shan, Zifei and He, Junxian},
  booktitle = {Conference on Language Modeling (COLM)},
  year      = {2024},
  eprint    = {2404.09937},
  archivePrefix = {arXiv}
}

@article{li2024evaluating,
  title   = {Evaluating Large Language Models for Generalization and Robustness
             via Data Compression},
  author  = {Li, Yucheng and Guo, Yunhao and Guerin, Frank and Lin, Chenghua},
  journal = {arXiv preprint arXiv:2402.00861},
  year    = {2024}
}

@article{pan2025understanding,
  title   = {Understanding {LLM} Behaviors via Compression: Data Generation,
             Knowledge Acquisition and Scaling Laws},
  author  = {Pan, Zhixuan and Wang, Shaowen and Li, Jian},
  journal = {arXiv preprint arXiv:2504.09597},
  year    = {2025}
}

@article{long2026benchmarking,
  title   = {Benchmarking Language Modeling for Lossless Compression of
             Full-Fidelity Audio},
  author  = {Long, Phillip and Novack, Zachary and Donahue, Chris},
  journal = {arXiv preprint arXiv:2603.08683},
  year    = {2026}
}

@article{lester2024training,                            % UNVERIFIED
  title   = {Training {LLMs} over Neurally Compressed Text},
  author  = {Lester, Brian and others},
  journal = {arXiv preprint arXiv:2404.03626},
  year    = {2024}
}

@article{computeoptimaltokenization2026,                % UNVERIFIED
  title   = {Compute Optimal Tokenization},
  journal = {arXiv preprint arXiv:2605.01188},
  year    = {2026}
}

@article{superbpe2025,                                  % UNVERIFIED
  title   = {{SuperBPE}: Space Travel for Language Models},
  journal = {arXiv preprint arXiv:2503.13423},
  year    = {2025}
}

@article{lengthmax2025,                                 % UNVERIFIED
  title   = {Length-{MAX} Tokenizer for Language Models},
  journal = {arXiv preprint arXiv:2511.20849},
  year    = {2025}
}

@article{bytestoideas2025,                              % UNVERIFIED
  title   = {From Bytes to Ideas},
  journal = {arXiv preprint arXiv:2506.14761},
  year    = {2025}
}

@article{nextpixel2024,                                 % UNVERIFIED
  title   = {Large Language Models for Lossless Image Compression:
             Next-Pixel Prediction in Language Space is All You Need},
  journal = {arXiv preprint arXiv:2411.12448},
  year    = {2024}
}

@article{lumi2026,                                      % UNVERIFIED
  title   = {{LUMI}: Tokenizer-Agnostic {LLM}-Based Lossless Image Compression},
  journal = {arXiv preprint arXiv:2607.08221},
  year    = {2026}
}

% --- F 节：arithmetic coding 方法学 ---

@article{heurteldepeiges2024compression,
  title   = {Compression via Pre-trained Transformers: A Study on Byte-Level
             Multimodal Data},
  author  = {Heurtel-Depeiges, David and Ruoss, Anian and Veness, Joel and
             Genewein, Tim},
  journal = {arXiv preprint arXiv:2410.05078},
  year    = {2024}
}

@article{tsai2026revisiting,
  title   = {Revisiting Data Compression with Language Modeling},
  author  = {Tsai, Chen-Han},
  journal = {arXiv preprint arXiv:2601.02875},
  year    = {2026}
}

@article{tacconelli2026nacrith,
  title   = {Nacrith: Neural Lossless Compression via Ensemble Context Modeling
             and High-Precision {CDF} Coding},
  author  = {Tacconelli, Roberto},
  journal = {arXiv preprint arXiv:2602.19626},
  year    = {2026}
}

@techreport{bellard2021nncp,                            % UNVERIFIED
  title       = {{NNCP} v2: Lossless Data Compression with Transformer},
  author      = {Bellard, Fabrice},
  institution = {Amarisoft},
  year        = {2021},
  url         = {https://bellard.org/nncp/nncp_v2.1.pdf}
}

@misc{bellard2023tszip,                                 % UNVERIFIED
  title  = {ts\_zip: Text Compression using Large Language Models},
  author = {Bellard, Fabrice},
  year   = {2023},
  url    = {https://bellard.org/ts_zip/}
}

@article{duda2013ans,
  title   = {Asymmetric numeral systems: entropy coding combining speed of
             Huffman coding with compression rate of arithmetic coding},
  author  = {Duda, Jarek},
  journal = {arXiv preprint arXiv:1311.2540},
  year    = {2013}
}

@inproceedings{kipf2026waiting,                         % UNVERIFIED
  title     = {Waiting to Decompress: The Economics of {LLM}-Based Compression},
  author    = {Kipf, Andreas and others},
  booktitle = {Conference on Innovative Data Systems Research (CIDR)},
  year      = {2026}
}

@article{nnlcb2025survey,                               % UNVERIFIED 作者名单
  title   = {A survey and benchmark evaluation for neural-network-based lossless
             universal compressors toward multi-source data},
  journal = {Frontiers of Computer Science},
  volume  = {19},
  number  = {2},
  pages   = {192301},
  year    = {2025},
  doi     = {10.1007/s11704-024-40300-5}
}

@article{l3tc2024,                                      % UNVERIFIED
  title   = {{L3TC}: Leveraging {RWKV} for Learned Lossless Low-Complexity
             Text Compression},
  journal = {arXiv preprint arXiv:2412.16642},
  year    = {2024}
}

@article{statesmix2026,                                 % UNVERIFIED
  title   = {{StateSMix}: Online Lossless Compression via Mamba State Space
             Models and Sparse N-gram Context Mixing},
  journal = {arXiv preprint arXiv:2605.02904},
  year    = {2026}
}

@article{alphazip2024,                                  % UNVERIFIED
  title   = {{AlphaZip}: Neural Network-Enhanced Lossless Text Compression},
  journal = {arXiv preprint arXiv:2409.15046},
  year    = {2024}
}

@article{diffusetocompress2026,                         % UNVERIFIED
  title   = {Diffuse to Compress: Leveraging Diffusion {LMs} for Lossless
             Compression},
  journal = {arXiv preprint arXiv:2608.11249},
  year    = {2026}
}

@article{timeseriescompression2025,                     % UNVERIFIED
  title   = {Lossless Compression: A New Benchmark for Time Series Model
             Evaluation},
  journal = {arXiv preprint arXiv:2509.21002},
  year    = {2025}
}
```

---

## 不相关（记录在此以免重复检索）

- [Compression Laws for Large Language Models](https://arxiv.org/abs/2504.04342) ——
  **模型**压缩（剪枝 / 量化），不是"用模型压缩数据"。
- [Compression Scaling Laws: Unifying Sparsity and Quantization](https://arxiv.org/pdf/2502.16440) ——
  同一类别。
- Prompt 压缩综述（如 arXiv:2410.12388）—— 此处的 "compression" 指缩短 prompt，
  与信源编码无关。
