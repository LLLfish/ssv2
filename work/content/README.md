# Content A · Qwen 摄影主题预标注

[清单](qwen_content.jsonl.gz) 收录 2026-12-17 固定摄影快照的全部 9,424 条机器建议。原始任务 `accepted=false`，未见人工覆盖文件。清单供复核和重建候选划分使用，当前发布的 Format 模型没有使用这些标签。早期 `topics-review.csv` 的 220 行空表独立于这一批结果。

## 采集和核对

从审计池固定 7,233 张 fit 和 2,191 张 val。将最长边不超过 384 的 RGB 预览以 JPEG Q88 编码，按单图请求本地 Strata 服务。`compact.py` 指定 Qwen4-35B-A3B-Compact 和视觉侧模型，`label.py` 请求 `qwen4-35b-a3b-compact`，温度 0，禁用思考，最多输出 40 tokens。模型名依据启动配置、请求及运行日志，未另行验明权重文件哈希。没有在仓库保存预览或自由文本。

模型选择一个主主题、可选次主题和歧义标志。A–K 依次对应建筑街景、自然景观、植物、交通工具、室内场景、人群、天空与纹理、人像、动物、物品、食物。以 [summary.json](summary.json) 的英文枚举为准。旧 `CONTENT_SYMBOLS` 和 Say 提示词中的主题不能按位置直接替换这些标签。

按原图 `sha256` 对齐快照、预测、亮度统计、自动方案、复核队列、歧义表和 [参考索引](../../seev2/references.csv.gz)。所有键唯一且匹配，原始三符号输出已重新解析并比对。原始输入文件摘要保存在 `summary.json`。持有该批原始记录时可以运行 `python seev2/content.py <原始记录目录> --out scratch/content` 重建并核对解压后的 `jsonl_sha256`。

## 划分和使用边界

| role | JPEG | PNG | 总计 | 需复核 | 预缓存命中 |
|---|---:|---:|---:|---:|---:|
| fit | 2,371 | 2,371 | 4,742 | 2,592 | 4,228 |
| tune | 468 | 468 | 936 | 461 | 839 |
| eval | 468 | 468 | 936 | 440 | 836 |
| 合计 | 3,307 | 3,307 | 6,614 | 3,493 | 5,903 |

`role=null` 的 2,810 张仍有预测，未入选方案。`plan_index` 是 `planA_auto.jsonl` 的零基行号。原拟合池只供 fit，原留出池供 tune 和 eval。原脚本使用种子 20261217，按来源分层，拟合侧保留 JPEG 并用 PNG 逼近主题配额。每组编码数相等，主题配额未完全满足。不得与标注前的 seed 方案混用。

全量有 5,400 条 `needs_review=true`。出现次主题、模型标为歧义或预览灰度低于 32 的像素占比 `dark_fraction≥0.8`，满足其一便进入复核队列。歧义 69 条、偏暗 1,189 条，条件有重叠。未触发复核规则也不代表经过人工审核。

入选的 6,614 张有 711 张未命中 `precache16`。tune 中 12 张、eval 中 8 张没有进入后来选定的 2,510 张摄影留出池。保留原方案，未擅自替补。正式拟合前还需处理这些差异、主题复核、场景去重和测试集隔离。

```python
import gzip, json
with gzip.open("work/content/qwen_content.jsonl.gz", "rt", encoding="utf8") as f:
    rows = list(map(json.loads, f))
plan = sorted((r for r in rows if r["role"]), key=lambda r: r["plan_index"])
review = [r for r in rows if r["needs_review"]]
assert (len(rows), len(plan), len(review)) == (9424, 6614, 5400)
```
