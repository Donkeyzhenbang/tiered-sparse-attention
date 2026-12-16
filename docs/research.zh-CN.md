# 分层稀疏注意力调研与实验设计

调研日期为 2026-12-16。以下链接固定在审阅的代码版本。研究对象是单卡解码，索引器已选好物理行，部分 KV 驻留显存，其余驻留锁页内存。目标是控制每步的临时显存，保留完整选择结果，研究在什么负载下值得把冷行暂存到 GPU。范围不含从模型推断下一步索引、完整推理服务和裸盘驱动。

## 四条已有路径

| 项目 | 已有能力与源码依据 | 对项目的约束 |
|---|---|---|
| [MFlashKV](https://github.com/MiniMax-AI/MFlashKV/blob/839b4521682330b5d88a4cdbbef593831fce250f/README.md) | 每个 IoLink 拥有队列，设备代码提交和检查 4 KiB I/O，支持本地 NVMe 和远端路径。[CUDA 批处理](https://github.com/MiniMax-AI/MFlashKV/blob/839b4521682330b5d88a4cdbbef593831fce250f/src/cuda/batch_kernels.cu) 与 [PureLRU](https://github.com/MiniMax-AI/MFlashKV/blob/839b4521682330b5d88a4cdbbef593831fce250f/lru/cuda/lru.cuh) 已涵盖设备侧 I/O 和缓存映射、淘汰。 | 不把 GPU 发起读取和 GPU LRU 当作独创。本项目读 pinned DRAM，比较单位为 KV 行。SSD 队列、4 KiB 放大、网络和存储持久性均未验证。 |
| [SGLang HiSparse](https://github.com/sgl-project/sglang/blob/4598ca96ecd29daee78387030f14aa10c8ad5075/docs/docs/advanced_features/hisparse_guide.mdx) | 索引器选择 Top-K，长请求经命中判断、LRU 调整和按需换入，再做注意力。支持异步备份与 PD 直接传到 Host。[池的映射](https://github.com/sgl-project/sglang/blob/4598ca96ecd29daee78387030f14aa10c8ad5075/python/sglang/srt/mem_cache/hisparse_memory_pool.py) 服务于跨步驻留。 | [#56090](https://github.com/sgl-project/sglang/pull/56090) 在审阅时为开放提案，探索统一地址、原地读取与 Host 行缓存。我们把跨步驻留交给外部，只决定当前 step 哪些冷行值得暂存，不能用自写直读基线代称 SGLang 实测。 |
| [LMCache](https://github.com/LMCache/LMCache/blob/7b94e187e5916aa6ba733f5c1f2bf90622c4a130/README.md) | [存储管理](https://github.com/LMCache/LMCache/blob/7b94e187e5916aa6ba733f5c1f2bf90622c4a130/lmcache/v1/distributed/storage_manager.py) 管理分层预取与淘汰，[引擎驱动传输](https://github.com/LMCache/LMCache/blob/7b94e187e5916aa6ba733f5c1f2bf90622c4a130/lmcache/v1/multiprocess/modules/engine_driven_transfer.py) 有存取生命周期和传输接口。 | 更适合管理对象、前缀和跨请求复用。本项目假定物理行已经可访问，调用者保证内容和地址生命周期。跨机器迁移、多租户、可见性和版本所有权仍归上层。 |
| [FlashMLA](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L85-L112) | 稀疏解码支持主缓存、额外缓存、各自长度、sink 等。调度元数据复用对长度有约束。额外 KV 池本身不等于 Host 换入。 | 仓库独立实现简化的 BF16 多查询稀疏注意力，使用分离 K/V 和自然对数 LSE。没有把低维实验等同于 DeepSeek MLA、FP8 或其吞吐。 |

## 最接近的对照

之前的 [FlashInfer #10549](https://github.com/flashinfer-ai/flashinfer/pull/10549) 关闭未合入。它按冷热分流、对冷行去重、双流重叠、合并 LSE。其说明要求按最坏情况预留暂存区，否则超预算可能截断。原文中 5090 的合成数据仅描述当时实现。新问题是当暂存行数严格小于本步不同冷行数时，哪些行应该保留，未入选的行怎样参与注意力。前一版的串行分流基线也无法单独回答去重后做一次完整注意力的代价。

[HiSparse 论文](https://arxiv.org/abs/2608.07009) 聚焦常驻热缓存和请求容量。[ShadowKV](https://arxiv.org/abs/2410.21465) 涉及低秩键、选择性恢复和异步搬运。[MFlashKV 论文](https://arxiv.org/abs/2612.09588) 涉及存储软硬件协同。本轮还查了 [vLLM HiSparse](https://docs.vllm.ai/en/latest/design/hisparse/) 和 [LeanSparse](https://arxiv.org/abs/2611.04671)。这些工作已经覆盖了分层、选择性读取、缓存复用等思想。公开检索无法证明算法首创。

## 可独立实现的研究问题

把同一步所有查询的物理冷行引用合并统计。设一行字节数为 R，行 i 在索引矩阵出现 fᵢ 次。若一次读取服务一组查询头，头组数为 G，则直接读取这行的逻辑请求量为 G fᵢ R，先搬到显存只需要 R 的 Host 读取。在同尺寸、等读代价、不计缓存及规划成本的模型下，给暂存区的一行预算带来的节省为 (G fᵢ − 1) R。交换任意已选低分行和未选高分行不会增加请求量，故可将预算分配给得分最高的行。相同物理行在 softmax 中的多次出现仍然各占一项。硬件缓存与合并事务会改变实际 PCIe 流量，这一估计不能当计数器实测。

**首版实现的独立功能**是固定形状 CUDA Graph 内，根据本步索引分布选择暂存集，剩余引用直接从锁页内存走 UVA；每一行都参加归一化。无需逐步读回命中率。预算约束的是冷 KV payload，索引、统计、频次直方图和 split 临时空间必须单独核算。首版采用统一物理行号和单个 KV head；模型按层调用，多个请求共享的行必须具有同一物理地址语义。

## 实验判据

1. 强基线包含零暂存直接读、同容量无频次优先的暂存、全量去重暂存后一次 attention，以及全显存数值参考。按相同查询、索引、输出精度和捕获方式计时，规划与 gather 计入耗时。
2. 独立扫描唯一冷行数、引用偏斜、暂存预算和头数。用全显存 FP32 参考核验输出及 LSE，覆盖全热、全冷、重复、空行、非整块、非法索引和改输入重放。以全量暂存、同预算策略、零暂存为三个不同问题的对照。
3. 若引用均匀或有效复用低，额外规划可能得不偿失。即便逻辑字节下降，时延也可能倒退。只在实测范围内报告，不将稀疏层延迟换算成服务 TPOT。先用本机 GPU 验证机制，真实 trace 与目标设备上的迁移性另测。
4. 首轮后再评估持久缓存、按层预取及与上游对接。保留直读路径作回退，先证明规划的边际价值，再考虑双流增加的同步与临时开销。

## 首轮验证与决策

在 RTX 4060 Ti 上，同一套代码按三种分布重放 CUDA Graph。B=16、H=8、K=1024、D=128，冷行共被引用 8,192 次。三次不同随机种子的中位数见 [结果表](../README.md#measurements) 和 [逐轮记录](../benchmarks/results)。

- 若 128 行各被 16 个查询共享，另外 6,144 行各用一次，暂存 128 行便能消除模型中所有重复 Host 读取。直读 345.71 µs，按频次暂存 278.91 µs，按原子申请顺序暂存 344.07 µs，全量暂存 317.89 µs。按频次暂存的总工作区约 1.13 MiB，其中冷行数据只有 64 KiB。
- 若同样 1,920 次额外引用分散到 1,920 行，只有 128 次重复读取可以被消除。按频次暂存 351.30 µs，与直读的 352.56 µs 接近，全量暂存只需 312.51 µs。全部冷行唯一时，直读最快。仅凭 miss rate 或唯一行数无法选择策略。
- H=64、K=2048 的单个种子中，集中复用时按频次暂存 4,610.91 µs，全量暂存 1,297.33 µs。当前每组八个头共享一次读取，多头组放大了未暂存行的代价。下轮先在本机验证跨头组复用与按块分批搬运，再在目标机器复测。补充固定 K=1024 的同种子对照，H 从 8 增至 64 后，按频次暂存与全量暂存的延迟从 278.91 / 311.48 µs 变为 2,007.09 / 629.33 µs。固定 H=8 只增加 K 至 2048 则为 628.80 / 708.33 µs。高头数是优先调查的变量，具体访存瓶颈尚待硬件计数器确认。

32 项本机用例通过，三种 Compute Sanitizer 检查均为零错误，racecheck 无告警。另以全热和全冷两步人工索引检查了 trace 入口。当前仅验证了单卡 BF16 稀疏 MQA。真实索引的复用分布、模型集成、SM120 的可迁移性仍待验证。建议拿到有代表性的脱敏索引并完成多头对照后再租 RTX PRO 6000。
