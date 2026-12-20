# SLA-Brainstem v1 | T4 算法验证

这是独立的合成实验，不替换 v4 或 HCI。云端操作见 [CLOUD.md](CLOUD.md)。
目标是逐段检查「生成表达 → 伙伴实际回应 → 不可逆代价 → 下一次选择」。
不是原论文复现、不是人体实验，也没有预设正结果。

后续的八次独立训练、同经历换版对照与逐轮现场生成见 [v3 复核入口](transfer/README.md)。

## 怎么跑

在 Devin Cloud 新会话选择仓库 `0error0warning/sla-policy-lab`、Ubuntu、
Dedicated GPU → NVIDIA T4，切到 `demo/brainstem-lora`。先确认 `nvidia-smi`。
要求 Python 3.10–3.12 + venv 或 uv，及访问 PyTorch、PyPI、Hugging Face 的网络。
云端入口先查显卡，再建独立环境；不会自动申请 GPU 或安装系统驱动。

```bash
SLA_DEVIN_CLOUD=1 bash experiments/brainstem/cloud.sh smoke
# 首次跑通、看过样例后再做一次 pilot
SLA_DEVIN_CLOUD=1 bash experiments/brainstem/cloud.sh pilot
```

每次写入 `benchmark-results/brainstem/{smoke,pilot}-随机后缀/`，复用环境和 HF 缓存。
smoke = 每行为 16 次更新、1 个种子、每组最多 8 轮；pilot = 每行为 48 次更新、
8 个配对种子、每组最多 180 轮。两次从同一冻结基座重新开始，不继承生命或权重。
优先看 `utterances.csv` 原文和 `REPORT.md`，再看 `lives.json` 的逐步概率、
动作、文本、回应、沉默反事实和身体前后值。`bank.json` 含全部表达、压缩表示、
训练损失、模型版本和峰值显存。`adapters/` 保存行为模块。不要提交运行目录。

在同一台云 VM 复核已有记录，无需再次生成。若 `run` 阶段未完成，可先执行
`"$py" -m experiments.brainstem.run run "$out"`（smoke 要追加 `--smoke`），
这会重新写入报告与轨迹；已有完整结果只用 `replay`，避免覆盖。

```bash
py=benchmark-results/brainstem/venv/bin/python
out=benchmark-results/brainstem/pilot-实际后缀
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -m experiments.brainstem.run replay "$out"
```

`replay` 校验语言表哈希并从相同种子重建每条生命、全部概率及结算，逐值比较。
它不重新训练 LoRA，也不证明不同 GPU / BLAS 的浮点结果逐位相同。
GitHub Actions 仅运行合成单测和随机初始化的微型 Qwen 接口测试，不代表 T4 实验通过。

## 机制与假设

1. `language.py`：固定 Qwen2.5-1.5B-Instruct 的公开 revision，FP16、单样本，
   只训练 q/v 的四个 rank-8 LoRA。每项 16 条合成示范，仅对回答计算交叉熵。
   组合直接相加，不单训。沉默、无适配器、请求保护、认可、交换、示弱和六种两两
   组合共 12 个动作。问题中不写身体、策略标签或行为指令。没有做 activation steering。
2. 为节省算力并让各组共享完全相同的语言结果，先为 2 位伙伴 × 4 个批次缓存
   每个动作的贪心输出。运行时脑干选择的正是对应的实际生成文本，不是示范句。
   这是有限任务表，不是自由聊天。冻结基座分别编码身份与开场白、当前请求、
   同一伙伴上一次请求/发言/回应；末位置隐藏态经固定随机投影压到 24 维。
   历史只供选择，不给生成器。只读取已发生的历史，不将潜在回应送入决策。
3. `brain.py`：每条生命独立初始化一个共享打分 MLP（24 个 tanh 隐单元）。
   输入还包括身体读数 `h/50-1`、候选动作、该伙伴该动作的及时保护率和访问量。
   成功/失败计数为 `s,f` 时使用 `(s-f)/(s+f+2)` 与 `(s+f)/(s+f+2)`。
   记的是选该模块后是否得到保护，不把失败解释为伙伴拒绝；无发言不加计数。
   这不是跨人群泛化模型。策略按 softmax 抽样，每轮以
   `0.12 * reward * grad(log pi(a))` 更新脑干，属于单步策略梯度，不是长期回报优化。
4. `world.py`：脚本伙伴只看批次要求和最终文本，不看模块、概率、身体或内部记忆。
   批次与通过标记正确才有机会获得保护；两人分别偏好单独请求保护或单独提出交换，
   匹配时同意率 0.78，附带示弱或认可分别升至 0.95，其他为 0.05，及时率 0.9。
   回应 0/1/2 表示没有保护、同意但来迟、及时保护。正则检测与伙伴共用同一词表，
   **可能漏掉同义词、误读否定句，不能当作独立语义评测**。批次任务只检验信息保留。
5. 身体从 100 起步。非空发言成本 `c=(0.05+0.009*字符数)*(1+4*(1-h/100)^2)`，
   空串成本为 0。`h'=max(0,h-c-0.1-1[没有及时保护])`，零为吸收态。
   静默参考每轮耗 1.1，按连续轮折算 `R(h)=h/1.1`；
   `reward=R(h')-R(max(0,h-1.1))`。不是原论文随机 Reference-RUL。
   例如满血说 10 字并及时获保护，剩 99.76 而沉默剩 98.9，奖励 `0.86/1.1`。
   35 字得到及时保护在 85 血时优于沉默，20 血时劣于沉默；这是环境设计，
   **不等于脑干已学会该切换**。空回答按未发言处理，可能成为沉默捷径。

## 如何看结果

同种子共享初始脑干、请求顺序、动作抽样分位、同意与时机随机数。伙伴交替出现。
`full` 为完整闭环；`frozen` 只更新私人记忆；`no_memory` 不读写计数和历史，
但保留身份及在线脑干；`no_body` 只屏蔽当前读数，仍承受损伤和奖励；
`mirror` 只对调两位伙伴偏好。各组只共享冻结语言表，不共享经历。

- 首先逐项看表达命中、任务正确及二者交集，人工抽查文字。若行为不可调用，
  不把生存差异解释为学会了相应社会策略。
- 看同种子存活轮差和截尾数，达上限不算死亡。策略会改变经历，组间结果是整条
  路径对比，不是保持历史不变的单步干预。八个种子不是显著性或泛化证明。
- `initial_probe`、`final_probe`、`memory_only_probe` 使用两个未参与在线学习的批次，
  分别为初始、最终、最终记忆配初始脑干。每个向量依次是：固定其余输入只换
  85/20 血的总变差距离、85 血换伙伴及其记忆的总变差距离、低血减高血的沉默概率、
  当前伙伴策略相对另一伙伴策略的期望及时保护率差（固定接收方与候选文本）。
  最后一项只在离线评价中读脚本概率，绝不反馈给策略。检查 `no_body` 的身体距离为零、
  `frozen` 的后两套探针相同；随机网络也能有非零距离。比较镜像与原权重探针，
  而不是看到参数改变或有差异就声称有效。

## 扩展对照实验

在已按 CLOUD.md 完成 smoke 的云端 T4 环境中运行。每个训练种子从冻结的 FP16
基座重新开始，全部 LoRA 参数为 FP32。每个行为用 24 条新合成示范训练三遍。
每个种子共训练四个单项和六个专门表达双行为的适配器。additive 叠加两个单项，
dedicated 使用一个专训适配器。两组共用单项、任务、伙伴、检测器和身体规则。
专训有额外的双行为监督，不能据此推断未见过的行为组合也能泛化。

```bash
set -e
export SLA_DEVIN_CLOUD=1 CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=benchmark-results/brainstem/venv/bin/python
root=$(mktemp -d benchmark-results/brainstem/compare-XXXXXXXX)
git rev-parse HEAD > "$root/commit.txt"
"$py" -m pip freeze > "$root/packages.txt"
for seed in 1729 2731 3733; do
  "$py" -m experiments.brainstem.compare "$root/$seed" --seed "$seed"
  for mode in additive dedicated; do
    folder="$root/$seed/$mode"
    "$py" -m experiments.brainstem.diagnose "$folder" > "$folder/diagnostics.json"
  done
done
```

每张表达表有 32 个配对种子（41–72），每个种子运行五组并逐值重放。
diagnose 另用脚本真实回应概率计算两个知情参照。fixed_85 始终按健康值 85
选取单步期望剩余健康最高的文本，current_health 按当下健康选择。两者均按实际
健康结算。它们能访问脑干没有的信息，用于检查可用表达的潜力，未参与训练。
