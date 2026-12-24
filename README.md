# SSv2 · Say v2 与 See Format

## 简介
Saysee，面对图像鉴伪检测任务。基于 https://arxiv.org/abs/2611.22650v2 进行不完全复现。
我们尊重原作者的成果，并对他们的视觉骨干理解、真实参考工作表示认可

**当前版本支持 PE 和 MoE 的 Say v2 评分、八来源 Format 校正与独立留出回放。** Type、Content、统一摄影标准化和 24 集评测尚未验收。

[交接文档](seev2/HANDOFF.md) · [参考图来源索引](seev2/references.csv.gz) · [复算结果](seev2/audit.json) · [Qwen Content 预标注](work/content/README.md) · [历史构建说明](docs/legacy-20261215.md)

## 无图快速验证

在仓库根目录运行。示例和评分只需 Python 与 NumPy，无需 GPU 或骨干权重。

```powershell
python seev2/score.py --model pe
python seev2/score.py --model moe
python -m unittest seev2.test_score
```

示例各打印三行 `say,format_offset,say_format`。最后一列等于前两列之差，数值越大越偏向生成图。已有官方五裁剪均值特征时，给评分命令添加 `--features input.npy --out scores.csv`。输入维度分别为 PE 1,280、MoE 1,024。

## 2026-12-24 验收快照

| 骨干 | Format 校正前 RMS | 校正后 RMS |
|---|---:|---:|
| PE-Core-G14-448 | 0.0064547980 | 0.0011741142 |
| MoEViE-H14-448 | 0.0041321291 | 0.0006487367 |

- `results/{pe,moe}/say.pt` 为文本方向与嵌入，`work/r16/*-eight.pt` 为对应联合权重。`seev2/*.npz` 为便携评分参数。
- [Content A 清单](work/content/qwen_content.jsonl.gz) 包含 9,424 条 Qwen 机器预标注，按原图 SHA-256 关联来源。自动方案选入 6,614 张，尚待人工复核。参见[字段和统计](work/content/README.md)。
- `work/r16/*.jsonl.gz` 保留原始行序，以图像哈希代替本机路径。291 张底图各有 133 条件，共 38,703 行，其中 211 张用于估计和调温，80 张独立留出。RMS 衡量条件平均分数偏移。
- 原图、骨干权重与大型缓存均单独保管。回放使用 `python seev2/score.py --model pe --replay --archive packs/core.zip`，第二个骨干改用 `--model moe`。
- 历史构建脚本可通过 `SSV2_DATA_ROOT`、`PE_DDA_ROOT`、`PE_G14_WEIGHTS`、`MOEVIE_REPO`、`MOEVIE_CKPT` 指定资源。默认从仓库相对目录查找，按需设置环境变量。
