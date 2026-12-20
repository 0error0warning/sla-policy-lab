# SLA-Brainstem v3 复核入口

主比较、样本和判据见 [方案](PROTOCOL.md)。[补充诊断](DIAGNOSTICS.md) 记录换版通知、时延、互动留出、现场生成、相同请求重生成与事实翻转。[读表规则](READING.md) 说明如何遮住来源评估文字。

所有命令从仓库根目录执行。实验使用 Devin Cloud T4，沿用 [云端说明](../CLOUD.md) 建好的 Python 3.10–3.12 环境。只复核轨迹时，Python 和 NumPy 2.2.6 即可。生成、恢复权重与现场发言使用相同的冻结模型和 GPU 环境。汇总另需 pandas 2.3.3。用单线程 BLAS 复算，机器或 BLAS 不同时，浮点末位可能有差异。

## 快速复核交付数据

将解压后的数据根目录传给 `root`，下方假设各训练种子的数字目录直接在其下。为避免覆盖原始记录，生成类命令均用空白的新目标。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=benchmark-results/brainstem/venv/bin/python
root=benchmark-results/brainstem/v3
"$py" -m unittest discover -s tests -p test_brainstem.py -v
for seed in 4011 5021 6031 7041 8051 9061 10071 11081
do
  dir="$root/$seed"
  "$py" -m experiments.brainstem.transfer.simulate replay "$dir"
  "$py" -m experiments.brainstem.transfer.diagnostics replay "$dir"
  "$py" -m experiments.brainstem.transfer.perception replay "$dir"
  "$py" -m experiments.brainstem.transfer.audit "$dir" --verify
  "$py" -m experiments.brainstem.transfer.live replay "$dir"
  "$py" -m experiments.brainstem.transfer.batch_live replay "$dir"
done
```

模拟重放先核对表达表、事件和指标文件的 SHA-256，再从随机种子重算选择、发言、反馈、身体和全部诊断指标，比较逐条编码的累计摘要。现场重放用已录制的输入向量、文本、读出及历史向量，重算动作分布、回应和生命结算。训练权重与原始传感记录的完整性由交付包总清单另行保证。

仅计算预定主结果时可在同一环境中执行以下命令。第一行独立用批量回归复核每个配对的原始分数，并写入新文件。

```bash
"$py" -m experiments.brainstem.transfer.verify_primary "$root" "$root/reconstruction-check.csv"
"$py" - "$root" <<'PY'
import sys
from pathlib import Path
from experiments.brainstem.transfer.paired import primary
pairs, means, result = primary(Path(sys.argv[1]))
for row in means:
    print(row)
print(result)
PY
```

## 从头重做

每次创建独立输出目录。保留驱动和依赖记录以及 Git 提交。运行中应检查每个种子的日志，失败时保留部分输出。原始数据不进 Git。

```bash
set -eu
nvidia-smi
export SLA_DEVIN_CLOUD=1 CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=benchmark-results/brainstem/venv/bin/python
root=$(mktemp -d benchmark-results/brainstem/transfer-XXXXXXXX)
git rev-parse HEAD > "$root/commit.txt"
"$py" -m pip freeze > "$root/packages.txt"
"$py" -m experiments.brainstem.check_adapters
nvidia-smi > "$root/nvidia-smi.txt"
for seed in 4011 5021 6031 7041 8051 9061 10071 11081
do
  dir="$root/$seed"
  "$py" -m experiments.brainstem.transfer.generate "$dir" --seed "$seed"
  "$py" -m experiments.brainstem.transfer.simulate run "$dir"
  "$py" -m experiments.brainstem.transfer.simulate replay "$dir"
  "$py" -m experiments.brainstem.transfer.diagnostics run "$dir"
  "$py" -m experiments.brainstem.transfer.diagnostics replay "$dir"
  "$py" -m experiments.brainstem.transfer.perception run "$dir"
  "$py" -m experiments.brainstem.transfer.perception replay "$dir"
  "$py" -m experiments.brainstem.transfer.audit "$dir"
  "$py" -m experiments.brainstem.transfer.live run "$dir"
  "$py" -m experiments.brainstem.transfer.verify_generation "$dir"
  "$py" -m experiments.brainstem.transfer.verify_live "$dir"
  "$py" -m experiments.brainstem.transfer.batch_live run "$dir"
  "$py" -m experiments.brainstem.transfer.factual "$dir"
done
"$py" -m experiments.brainstem.transfer.activation "$root" "$root/activation"
"$py" -m experiments.brainstem.transfer.verify_primary "$root" "$root/reconstruction.csv"
"$py" -m experiments.brainstem.transfer.blind "$root" "$root/masked.csv"
```

把空白表交给未看过带标签原文的读者，按照读表规则打分，另存 UTF-8 的 `rated.csv`。同一批数据可用已有标注复核。重新生成的文字有变动时需要重新读表。将汇总工具的 Python 解释器指向带有 pandas 的环境。

```bash
"$py" -m experiments.brainstem.transfer.blind "$root" "$root/rated.csv" --score "$root/joined.csv"
python3 -m experiments.brainstem.transfer.summarize "$root" "$root/summary"
```

## 第二个模型的文字复核

在两种现场轨迹都完成后执行。评分进程在 Cloud T4 上运行，默认从 Hugging Face 获取固定版本的 Phi-4-mini-instruct，也可用 `--source` 指向已下载的相同快照。只加载本地 Transformers 实现和 safetensors。前处理及关联只需要 NumPy。

```bash
"$py" -m experiments.brainstem.transfer.second_reader prepare "$root" "$root/reader-sheet.csv"
"$py" -m experiments.brainstem.transfer.second_reader rate "$root/reader-sheet.csv" "$root/second-reader"
"$py" -m experiments.brainstem.transfer.reader_audit "$root" "$root/reader-audit"
python3 -m experiments.brainstem.transfer.sensitivity "$root" "$root/sensitivity"
```

最后两行可用已有评分复核，需指定新的输出目录。`reader_audit` 核对原文、两种选项顺序的分数和文件摘要，再写出检查题、去重表、逐项一致率、原抽样、完整表达表和带实际回应的现场发言。判定和计数规则见 [读表规则](READING.md)。`sensitivity` 需要 pandas。它输出三种听者下的逐训练结果和逐行动贡献。`allocations.csv.gz` 保存每个首步探针的全部候选，仅用于离线核算。

## 换版记录重置的独立复现

[第二批方案](REPLICATION.md) 只检验重置的交互效应。与主样本分开存放。需要重新训练时使用新的目标目录。复核已有结果可直接执行最后一行，输出目录必须尚未创建。汇总前会重放全部前缀并独立复算四个条件。

```bash
set -eu
export SLA_DEVIN_CLOUD=1 CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=benchmark-results/brainstem/venv/bin/python
rep="$root/replication"
nvidia-smi
for seed in 12091 13101 14111 15121 16131 17141 18151 19161
do
  "$py" -m experiments.brainstem.transfer.replication train "$rep" --seed "$seed"
  "$py" -m experiments.brainstem.transfer.replication measure "$rep" --seed "$seed"
done
"$py" -m experiments.brainstem.transfer.replication summarize "$rep" "$rep/summary-check"
```

## 逐条追溯

- 训练种子、随机流、偏好方向组成配对键。再加表达方式和学习器，定位一条自主生命。每条生命独立初始化脑干和私人记忆，随后逐轮更新。相同随机数给不同方法提供相同的外生条件，行动产生的后续经历可以不同。
- 每个数字目录的 `bank.json` 包含模型版本、训练损失、权重摘要、原始请求、实际文本、读出和冻结特征。文本顺序为沉默、自然、四个单项、六个叠加、六个专训。外部提示只用于语言评分。对应的 `utterances.csv` 可按行看原文。
- `simulation/paths.jsonl.gz` 每行一条自主生命，顺序索引即零起点轮号。用 `case` 找请求、伙伴和口吻，`flip` 决定两人偏好是否互换。每轮存行动概率、所选行动的及时预测、实际文本、读出、事件、健康、成本与沉默反事实。原 MLP 和参照没有单独预测头，空值表示不适用。事件 0、1、2 依次为未提供、同意但迟到、及时。行为位从低到高为保护、认可、交换、示弱。
- `simulation/exposures.jsonl.gz` 的 additive、dedicated 两段分别是共用前缀。repair、stay 接在前者之后，reverse、stable、mirror、stranger 接在后者之后。每轮选择由共同随机排列指定。前缀后的交叉快照和干预分别保存在 `snapshots.jsonl.gz` 与 `crossed.csv`。每个流的探针编号取 `HELD_OUT[stream % 4]`。
- `simulation/matched.csv` 每行汇总同一时点两人和两种口吻。主比较取 repair、visits=0 的 direct 减 process。明细的 `forecast_mse` 是对 11 个可发言行动真实及时率的均方误差。知情参照仅用于离线比较。
- `replacement.csv`、`transport.csv`、`held_pair.csv` 分别检查通知、额外延迟和未交往过的组合。`body.csv` 记录各年龄仍在场个体的身体读数干预。`actions.csv` 汇总各行动的文字与回应。
- `response_updates.csv` 对稳定分支两位伙伴的首次新发言分别改变回应。每人每次按学习器和预测对象各有四行。`before` 是原及时率预测，`missed`、`late`、`timely` 是三种干预后的预测，`choice_` 各列给出同一模块在留出问题上的选择概率。未交付的机会记为 `eligible=0`，三个干预都留空。
- `live.json` 按实际动作生成新文本，`cache.csv` 单独比较同题批量与逐条生成，`factual.csv` 保留事实翻转时的提问、发言与逐字评分。
- `live_cache.csv` 是现场生命每一条实际非沉默请求的批量复核。多条生命在同一轮选择同一模块时共用一次回复，`uses` 给出实际使用次数。`live_inputs.csv` 按轮报告重新编码开场、问题和实际历史后的向量距离。
- `live_batched.json` 使用连续 32 题分块，从头跑完与逐条生成相同的现场随机流。`live_contrasts.csv` 的差值为分块减逐条。首次分歧以零为起点，空白表示共同在场期间该字段一直相同。
- `routing.csv` 记录开场向量推断的伙伴身份，`attribution.csv` 拆分文本、记忆对选择的影响。`extra_paths.jsonl.gz` 与 `extra_lives.csv` 为补充的身份、内容、时机对照。
- `reconstruction.csv` 是由原始经历用批量回归复算的主指标与代价分解。`activation/` 包含固定激活引导向量、同题回答和事实翻转输出。
- 汇总表中，`matched_contrasts.csv` 对遗憾和预测误差用“比较组减过程组”，`life_contrasts.csv` 对寿命和交付量用“过程组减比较组”。两者的正值均对过程组有利。训练种子是区间和符号检验的分析单位。只有预定主比较用于判断是否达到方案中的证据标准。
