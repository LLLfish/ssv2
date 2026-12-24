# SSv2 交接记录 · 2026-12-24

本版交付 **Say v2 + 八来源 See Format**。PE 和 MoE 都能从五裁剪特征评分，并在 80 张 Format 留出图上回放。Type、Content、统一摄影标准化和跨测试集隔离未验收。报告实验时请写「Say v2 + Format，八来源重建」，避免把三族旧参数拼入本版。

12 月 24 日根据原始构建清单、代码和缓存核对并回放。目标协议见 [SaySee v2 附录 A–C](https://arxiv.org/abs/2611.22650v2)。采集与划分遵循本项目清单，未核实与作者逐图相同。

## 一、从哪里开始

| 需求 | 入口与边界 |
|---|---|
| 只验证打分或输入已有特征 | `seev2/score.py` 和 `pe.npz`、`moe.npz`。只依赖 NumPy，内含三行示例特征与预期分数 |
| 追溯权重 | `results/{pe,moe}/say.pt` 含文本、嵌入和方向。`work/r16/{pe,moe}-eight.pt` 含最终方向、Format、清单摘要和增量标记。`*-eight.csv` 为按来源、条件拆开的残差 |
| 逐图找来源 | [references.csv.gz](references.csv.gz) 包含 13,772 行，另见 [来源配额](../work/complete/inventory.json) 和 [场景候选](../work/complete/audit16/report.json) |
| 核实 Content 预标注 | [Qwen 标注说明](../work/content/README.md) 和 [自动划分统计](../work/content/summary.json)。机器建议与人工验收分开记录 |
| 复核分数及来源 | [本次复算](audit.json)、[参考图文件校验](reference_audit.json)、[核心包摘要](SHA256SUMS) |

核心特征包 `core.zip` 单独保管，包内根目录为 `code/saysee-v2/`。仓库保留代码、权重、脱敏索引与审计结果，不含参考原图、预览、RAW、测试图或预训练骨干。只做评分和清单检查时无需特征包。

### 在仓库根目录运行

```powershell
python seev2/score.py --model pe
python seev2/score.py --model moe
$archive = 'packs/core.zip'
python seev2/score.py --model pe --replay --archive $archive
python seev2/score.py --model moe --replay --archive $archive
```

前两条各打印三行，内置数值断言。后两条需要本地核心包，先核对 [SHA-256](SHA256SUMS)，再按实际位置设置 `$archive`。脚本直接读取 ZIP 中的特征，校验原始清单和特征摘要，再逐图配对，预期两行 `80 x 133 PASS`。

要为自己的图片打分，先生成同骨干的五裁剪均值矩阵，每图一行，保留独立的行号与图片 ID 表。已有 PE 矩阵可用 `python seev2/score.py --model pe --features my_pe.npy --out my_scores.csv`。输出文件须为新路径。MoE 切换为 `--model moe` 并更换输入矩阵。单张也要保留第一维。无效行、维度不匹配、零向量和非有限值会被拒绝。脚本无法辨别同维但来自不同预处理的向量。

完整审计使用已解包的核心目录。实测 Python 3.13.5、NumPy 2.4.4、PyTorch 2.9.1 CPU。只对可信来源的文件运行，不使用 `python -O`。在仓库根目录执行以下命令，导出结果写入新目录，不覆盖原权重。

```powershell
python -m zipfile -e $archive scratch/unpacked
python seev2/audit.py scratch/unpacked/code/saysee-v2 --out scratch/audit
python -m unittest seev2.test_score
```

## 二、数据来源与逐图定位

下表按底图计数。Format 两列来自 `eight.jsonl` 的实际划分。摄影列来自候选审计和最终 `photo_candidates.jsonl`，摄影拟合与 Format 独立计数。摄影留出在 Wikimedia 的 541 个候选中选用 521 个。

| 来源 | Format 拟合 | Format 留出 | 摄影拟合 | 摄影入选留出 | 采集或转换依据 |
|---|---:|---:|---:|---:|---|
| HDR+ | 59 | 19 | 2,793 | 263 | Google HDR+ 的 merged.dng 显影或 final.jpg |
| MIT-Adobe FiveK | 43 | 16 | 1,468 | 275 | MIT CSAIL 的 FiveK DNG，另取 60 个场景做 JPEG 历史对照 |
| Wikimedia Commons | 40 | 16 | 267 | 521 | 文件页逐图索引，保留给定授权字段 |
| DIV2K | 10 | 0 | 262 | 42 | ETH Zürich 的 train HR 包 |
| LSDIR | 11 | 4 | 637 | 98 | Kaggle 镜像 naitikpal/lsdir-1-to-1000 |
| FODB | 8 | 3 | 426 | 21 | Kaggle 镜像 anubhavthood/forchheim-dataset，结合 member 定位 |
| Cube++ | 22 | 14 | 865 | 167 | Zenodo 4153431 的 PNG 分卷 |
| PASCALRAW | 18 | 8 | 649 | 121 | 曼海姆 RawDet-7 的 PASCAL_RAW NEF，未核对 Stanford 原包的逐字节一致性 |
| VISION | 0 | 0 | 0 | 631 | 佛罗伦萨大学 VISION 设备原生图 |
| raw.pixls.us | 0 | 0 | 0 | 371 | 逐文件 RAW 来源和显影记录 |
| 合计 | **211** | **80** | **7,367** | **2,510** | 另有 20 个未入选摄影留出候选 |

RAW 路径按条目核查 `decoder`、`raw_sha256` 或 `source_sha256`。PASCALRAW 的流程使用 rawpy 0.28.0、相机白平衡、关闭自动增亮、8 位 sRGB PNG。显影文件哈希与原片哈希应分开使用。部分 Format 来源本身是 JPEG，不能把整个池当作首次压缩的无损原片。

非摄影候选包含 NGA 896、Met 365、Doub7e/ArtBench-10 候选 249、Wikimedia 绘画 19、插画 144、渲染 67、文档 38、Apple Hypersim 600、rootsautomation/ScreenSpot 606 和 DocLayNet 600。总数 3,584，按来源封顶 3,570。ScreenSpot 上限 592，额外 14 张不能填平绘画缺 27 和插画缺 216。具体来源链接、归档成员和许可在逐图表内。942 条许可字段为空，保留未知状态，不能据此推断再分发许可。

`references.csv.gz` 按 `pool` 区分 format、fit、val、types。`sha256` 关联图像文件、场景复核与 Qwen 清单。`source_url` 和 `member` 分别用于查找公开来源与归档成员。`selected_val=1` 表示进入 2,510 张摄影留出。`precache_index` 为两骨干 `results/<模型>/precache16/precache16.z.npy` 的零基行号，空白表示该缓存未命中。Format 使用 `work/r16/eight.jsonl.gz` 的 `full_index`。按哈希重建路径，保持原行序。

仓库中的清单剔除了本地路径。预缓存中两条 WikiIllustration 旧记录曾用标题作为 ID，已按相同图像摘要对齐至主索引的页面 ID，特征和行号保持不变。`audit.json` 中 `grid_sha256` 绑定原始编码清单和权重，`published_grid_sha256` 与 `published_precache_sha256` 对应脱敏 JSONL 解压后的字节。`audit.py` 从可信原始包重导出上述清单。

```python
import csv, gzip
with gzip.open("seev2/references.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
missing = [r for r in rows if r["selected_val"] == "1" and r["precache_index"] == ""]
assert len(missing) == 533
print(missing[0]["source_url"], missing[0]["sha256"])
```

## 三、Say v2 与 See Format 如何结合

1. **骨干匹配。** PE-Core-G14-448 用 `pe` 和 1,280 维。MoEViE-H14-448 用 `moe` 和 1,024 维。对应权重身份或模型修订号见 `results/*/say.json`。
2. **视觉输入。** 解码首帧 RGB，短边小于 448 时按比例 bicubic 放大并取整，其余保持原尺寸。按左上、右上、左下、右下、中心取 448×448。每裁块向量各自 L2 归一化，等权平均得 z，保留均值模长。实现见 `g14/pe_g14/imaging.py` 与 `g14/moevie/saysee_moevie.py`。变更视图协议要独立验证。
3. **文本方向。** 422 条文本、50 组提示配对。归一化文本嵌入，按配对求生成与真实组的单位均值。生成组和同类型生成器名称组各占一半，归一化后减去真实组。先对类型内配对求平均，再对六种类型等权平均得到 w，不再单位化。文本与分组来自 `results/prompts.json`、`src/saysee/prompts.py` 和 `say.pt`。
4. **评分。** 用同一套八来源权重内的 w、判别参数和带符号偏移。`p = softmax(0.08 × (z @ a.T + intercept))`，`say = z @ w`，`format_offset = p @ off`，`say_format = say − format_offset`。0.08 乘在 logits 上。负偏移会提高分数。越高越偏向生成图。分数未校准为概率，没有通用真假阈值。
5. **方向一致性。** `audit.py` 从 Say 文本嵌入按建模流程重算，与两份八来源 w 的最大绝对误差均为 0。直接读取 `say.pt["w"]` 与最终 w 分别相差约 2.24×10⁻⁸ 和 1.12×10⁻⁸。严格回放用联合包内 w。替换提示、骨干或特征协议后需重新估计偏移并验证。

两套 `*.npz` 是从可信原始产物导出的 NumPy 参数，可用 `allow_pickle=False` 加载。每行输出依次为 Say、Format 扣分和扣分后的分数。若未来补齐其他族，须在同一方向和特征协议上分别拟合与验证，再从原始 Say 分数中扣除各族期望偏移。旧 `legacy_refs_*` 及四来源 `format4_refs_*` 仅供历史对照。

## 四、复现进度与验收依据

| 日期 | 已有证据 | 解释与限制 |
|---|---|---|
| 12 月 15 日 | 双骨干 Say、短边 bicubic 修复与三集历史回放 | 旧参考池的历史结果保留在核心包，不能按八来源计 |
| 12 月 16 日 | PE 经 266 行抽查后复用旧特征，增量计算并组装八来源矩阵 | 旧四来源 26,999 行，实际复用 26,866 行。增量清单 12,103 行含 266 行复测 |
| 12 月 17 日 | MoE 全量提取 38,703 行，失败 0。最终矩阵与 `results/moe/eight/eight.z.npy` 逐元素相等 | `gpu16.status=143`，后续队列 `moe-format-queue-20261217.status=1`，日志显示编码后导入 saysee 失败。后续有最终权重和一致的回放，未把原队列记成正常退出 |
| 12 月 17 日 | Qwen Compact 完成 9,424 条摄影候选机器标注，自动选入 6,614 张 | 5,400 条进入复核队列，原记录未验收 |
| 12 月 18 日 | 参考池自动核对和双骨干预缓存完成 | 场景隔离和人工验收仍未完成 |
| 12 月 24 日 | 重读参考文件哈希，重算方向与留出 RMS，对齐 Qwen 清单和参考索引 | 未重跑 GPU 编码或 Qwen 推理，未从原图重新拟合或逐图人工审核 |

**Format 验证。** 采用 `FIG3_FORMAT_CONDITIONS`。短边 448、512、614、768、1024、1536、原尺寸，各配 PNG、14 种 JPEG 和 4 种 WebP。旧 `FORMAT_CONDITIONS` 也有 133 项，只有 40 项重合。共 38,703 个唯一底图与条件配对。211 张先按 140/71 估计与调温，固定乘数后在 211 张上重拟合。另 80 张提供 10,640 行留出。先减同一图的 `1024_png` 分数，再对每个条件跨图求均值，最后对 133 个均值算 RMS。

| 骨干 | 原始 RMS | 扣除 Format 后 | 乘数 |
|---|---:|---:|---:|
| PE | 0.0064547980 | 0.0011741142 | 0.08 |
| MoE | 0.0041321291 | 0.0006487367 | 0.08 |

RMS 反映条件平均偏移。它不能代替检测 AUROC、独立摄影 σ 或真实域收益。两份 `*-eight.csv` 可进一步查看各来源的反向变化。

没有 24 个数据集 × 16 配对的完整验收记录。

### 接手后的优先顺序

1. **参考隔离。** 本次远端核对主审计表、摄影留出、eight、delta8、history、precache16、cross16 所涉及的 13,994 条唯一路径，SHA-256 不符 0。13,992 个不同摘要，两个插画文件各在旧池和新池有一份。主审计表内 13,772 个摘要互异。另有 79 组同场景线索，需人工处理并补参考与测试集的双骨干近邻排除。
2. **摄影与 Type。** 摄影拟合 7,367/9,724，其中 PNG 4,862、JPEG 2,505，缺 2,357 张 Wikimedia JPEG。Photograph 类型与 JPEG 拟合共享。补非摄影缺额并复核来源与编码。Type 审核表 3,410 行，accepted 非空 0；cross16 的 320 行仅支持来源均值差诊断。
3. **Content。** `audit.json` 中 `reviews.topics` 仅统计早期 220 行空白试表。独立的 [Content A](../work/content/README.md) 已有 Qwen 11 主题机器建议。优先复核队列、核对词表、检查样本隔离和 20 张留出差异，验收后再拟合。
4. **标准化及评测。** 2,530 个摄影留出候选中已选 JPEG、PNG 各 1,255。双骨干 precache16 各 11,620 行，拟合 6,233、留出 1,977、非摄影 3,410。已选留出在该缓存中缺 Wikimedia 468、PASCALRAW 65。先查其他同协议缓存，补齐后在隔离通过的 2,510 张上按骨干和方向计算 σ。冻结参数和工作点后再做全矩阵。

## 五、归档边界

核心包 14,458 个成员已与原始 SHA-256 核对。PE 八来源矩阵按旧缓存和增量清单重新组装，摘要与原矩阵一致。仓库保留 GPU 利用率和空闲显存检查。回放用 `score.py`，历史采集与构建脚本不属于回放流程。
