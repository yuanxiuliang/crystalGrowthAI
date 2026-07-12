# readme-v2.0.2

## 1. 版本定位

- `v2.0.2` 是从 `v2.0.1` 独立复制出来的目录。
- `v2.0.2` 的数据、资产、脚本、训练结果都只在 `model_iterations/v2.0.2` 内维护。
- 本版可以复用 `v2.0.1` 的代码骨架，但不能直接依赖其它版本目录下的清洗资产、词表、模型或报告作为本版正式输入。

## 2. 本版目标

`v2.0.2` 的目标是：在保留 `v2.0.0 / v2.0.1` 的标准 seq2seq Transformer 主干的前提下，只对“化学式字段表示”和“元素监督损失”做升级。

相对 `v2.0.0`，本版只做两类核心变化：

- 所有化学式字段从“整串化学式 token”改为 `canonical` 的“元素符号 + 计量序列”。
- 元素 token 的监督从硬 `cross-entropy` 改成带周期表距离的软监督。

本版不改主干网络，不引入 Magpie 特征，不引入高维元素属性向量，不切到候选库打分架构。

## 3. 化学式字段的统一表示

### 3.1 适用范围

以下所有化学式字段都统一使用同一种内部表示：

- 目标晶体 `formula`
- `raw` 化学式
- `adtv` 化学式

### 3.2 统一清洗契约

本版仍沿用 `v2.0.1` 的 `canonical formula` 清洗逻辑：

- 展开括号和子群乘系数
- 合并相同元素
- 按固定规则排序元素
- 固定计量精度
- 不做整式整体约分

因此，本版内部身份仍然是唯一 `canonical formula`。

### 3.3 序列化形式

化学式字段在 token 序列中不再展开成 `GROUP / PERIOD / Z`，只保留：

- 元素符号
- `STOICH_x`

推荐的元素块形式为：

```text
[ELEM] <ElementSymbol> STOICH_x [/ELEM]
```

推荐的化学式块形式为：

```text
[FORMULA]
[ELEM] Cu STOICH_1 [/ELEM]
[ELEM] Se STOICH_1 [/ELEM]
[/FORMULA]
```

说明：

- `Cu`、`Se` 这类元素符号 token 是表面语法。
- 模型内部监督单位对应的是离散 `element_id`，元素符号只是 `element_id` 的可读序列化。
- 周期表知识不再出现在输出字段中，只进入元素损失。

## 4. 元素监督的定义

### 4.1 元素预测目标

在每个元素符号位置，模型预测的是离散 `element_id`。

也就是说：

- 输出语法上看到的是元素符号 token
- 监督空间上对应的是 118 个合法元素类别

### 4.2 元素几何不再通过 `Z / group / period` 直接输出

本版不再把以下字段作为输出语法的一部分：

- `GROUP_k`
- `PERIOD_k`
- `Z_k`

原因：

- 它们会把元素身份拆成多个字段，增加学习负担
- `f` 区元素在粗糙 `group / period` 表示下容易退化
- 周期表知识更适合定义在元素之间的距离上，而不是定义在输出字段上

## 5. 周期表距离与软监督

### 5.1 元素布局表

本版需要在 `v2.0.2` 内新增一张显式元素布局表，例如：

- `model_iterations/v2.0.2/lib/config/element_layout.json`

这张表至少包含：

- 元素符号
- `element_id`
- 唯一的周期表二维坐标 `(x, y)`

坐标定义固定为：

- 对非 `f` 区元素：
  - `x = group`
  - `y = period`
- 对镧系 `La..Lu`：
  - `y = 6`
  - `x = 3 + i/15`
  - 其中 `i = 0..14`
- 对锕系 `Ac..Lr`：
  - `y = 7`
  - `x = 3 + i/15`
  - 其中 `i = 0..14`

要求：

- 118 个元素都必须有唯一坐标
- `f` 区元素也必须有唯一坐标
- 损失和评估都使用同一张表

### 5.2 元素距离

对任意两个元素 `e_i`、`e_j`，定义周期表距离：

\[
D(e_i, e_j) = |x_i - x_j| + \lambda_y |y_i - y_j|
\]

其中：

- `x`：元素在周期表版面中的横向坐标
- `y`：元素的化学周期
- `lambda_y`：纵向差异权重

直觉上：

- 横向跨族变化通常罚得更重
- 同族上下相邻元素罚得更轻
- 镧系和锕系保持在各自真实周期内，并被放置在 `group 3` 与 `group 4` 之间的连续区间

### 5.3 软目标分布

设当前真值元素为 `e*`，在“当前位置已被语法约束为元素位”的前提下，模型只在 118 个元素符号候选上取 logits，经 softmax 后得到条件分布：

\[
p(e \mid \text{element-slot})
\]

基于周期表距离定义软目标分布：

\[
q_{soft}(e \mid e^*) =
\frac{\exp(-D(e, e^*) / \tau)}
{\sum_{e'} \exp(-D(e', e^*) / \tau)}
\]

其中：

- `tau`：温度系数

实现约定：

- `q_soft` 在全部 118 个合法元素上归一化。
- 本版不额外引入局部邻域截断半径 `R`。
- 距离很远的元素仍会分到极小概率，但其权重会因指数衰减而自然接近于 0。

### 5.4 混合监督分布

为了既保留“必须命中真值元素”的硬约束，又保留“近邻元素轻罚”的软约束，本版使用混合分布：

\[
q_{mix}(e \mid e^*) = (1 - \alpha)\,\delta_{e=e^*} + \alpha\,q_{soft}(e \mid e^*)
\]

其中：

- `alpha`：软监督混合权重
- `delta_{e=e^*}`：真值元素 one-hot 分布

### 5.5 元素损失

元素位置的损失定义为：

\[
L_{elem} = - \sum_e q_{mix}(e \mid e^*) \log p(e \mid \text{element-slot})
\]

也就是：

- 表面上仍是交叉熵
- 但目标分布不再是纯 one-hot
- 元素相近性通过 `q_mix` 注入监督
- `p(e)` 的实现概率空间不是 full vocab，而是元素位上的 118 元素条件分布

## 6. 总损失

本版建议保留原有 token 训练框架，只对元素符号位置替换损失定义。

总损失定义为：

\[
L = L_{nonchem} + \lambda_{stoich} L_{stoich} + \lambda_{elem} L_{elem}
\]

其中：

- `L_nonchem`
  - 方法、结构控制 token、温度、时长等非元素 token 的普通 CE
- `L_stoich`
  - `STOICH_x` 的普通 CE
- `L_elem`
  - 第 5.5 节定义的元素软监督损失

这意味着：

- `STOICH_x` 先保持现有离散词表和硬 CE
- 元素符号位置单独使用软监督
- 其余 token 逻辑先保持不变

进一步的实现口径固定为：

- 元素符号位置不再参与普通硬 `cross-entropy`
- 元素符号位置只参与 `L_elem`
- `STOICH_x` 位置只参与 `L_stoich`
- 其他非元素非 `STOICH` token 只参与 `L_nonchem`

### 6.1 loss 的归一化方式

为了让 `lambda_elem`、`lambda_stoich` 具有明确含义，本版固定使用分组均值归一化：

- `L_elem`
  - 对所有元素符号位置取 mean
- `L_stoich`
  - 对所有 `STOICH_x` 位置取 mean
- `L_nonchem`
  - 对所有非元素非 `STOICH` token 位置取 mean

本版不使用“全序列统一求和后再混合”的方式。

补充约定：

- 单个训练 step 中，仍按当前 batch 内各组位置集合分别取 mean 形成反向传播 loss
- `epoch` 级别的 `train_loss / val_loss / best_val_loss`，统一按整轮累计分子与分母后再计算
- 因此 checkpoint 选择口径与本节数学定义严格一致，不是“batch mean 再求平均”

### 6.2 label smoothing 约定

本版固定如下：

- `L_elem`
  - 不额外施加 label smoothing
  - 原因是 `q_mix` 本身已经是软目标分布
- `L_stoich`
  - 训练阶段继续沿用现有普通 CE 的 label smoothing 配置
  - 验证阶段与 early stopping 统计不使用 label smoothing
- `L_nonchem`
  - 训练阶段继续沿用现有普通 CE 的 label smoothing 配置
  - 验证阶段与 early stopping 统计不使用 label smoothing

## 7. 推理与输出

### 7.1 推理目标

推理时模型直接在元素位置生成元素符号 token。

本版不需要再生成：

- `GROUP_k`
- `PERIOD_k`
- `Z_k`

### 7.2 beam search

本版最小实现下，beam search 仍沿用现有框架，但元素候选词表改为元素符号词表。

也就是说：

- 元素位置直接在 118 个元素类别中解码
- 周期表先验主要通过训练损失进入模型
- 推理阶段先不额外引入新的候选打分头

## 8. 资产与脚本独立性

`v2.0.2` 必须从本目录自己的原始数据独立重建资产：

- `model_iterations/v2.0.2/data/raw/merged_all.jsonl`
- `model_iterations/v2.0.2/data/cleaned/*`
- `model_iterations/v2.0.2/data/splits/*`
- `model_iterations/v2.0.2/features/*`
- `model_iterations/v2.0.2/lib/config/*`

后续需要在本目录内重建的关键配置包括：

- `element_layout.json`
- 新版 `input_vocab.json`
- 新版 `output_vocab.json`
- 新版 `stoich_vocab.json`

## 9. 预期改动文件

本版后续预计只在本目录内修改：

- `model_iterations/v2.0.2/src/preprocess.py`
- `model_iterations/v2.0.2/src/dataset.py`
- `model_iterations/v2.0.2/src/library.py`
- `model_iterations/v2.0.2/src/train.py`
- `model_iterations/v2.0.2/src/evaluate.py`
- `model_iterations/v2.0.2/src/predict.py`

当前阶段先固定 README，不大幅修改代码。

## 10. 建议默认超参数

以下是本版第一轮实现建议使用的默认值：

- `lambda_y = 0.6`
- `tau = 0.7`
- `alpha = 0.2`
- `lambda_stoich = 1.0`
- `lambda_elem = 1.0`

解释：

- `lambda_y`
  - 控制纵向距离惩罚强度
- `tau`
  - 控制软分布是否尖锐
- `alpha`
  - 控制 one-hot 与近邻软分布的混合比例
- `lambda_elem`
  - 控制元素软监督在总损失中的强度

## 11. 待敲定项

当前实现完成后，仍可继续复核以下事项：

- `STOICH_x` 是否完全沿用 `v2.0.1` 的词表与清洗精度

其余关键实现口径本 README 已视为固定：

- `element_layout.json` 使用当前 README 已定义的坐标规则
- 元素距离使用当前加权 Manhattan 形式
- `q_soft` 在 118 个元素上全量归一化
- 元素位上的 `p(e)` 定义为 118 元素子空间上的条件 softmax，而不是 full-vocab softmax
- 元素符号位置不再参与普通硬 CE
- `L_elem / L_stoich / L_nonchem` 都按各自位置集合取 mean
- `epoch` 级别的 loss 与 best checkpoint 选择，按整轮累计分子/分母后计算
- `L_stoich / L_nonchem` 仅在训练阶段使用 label smoothing，验证与 early stopping 不使用
- `alpha / tau / lambda_y / lambda_elem` 第一轮直接使用本 README 默认值

## 12. 本版非目标

- 不引入 Magpie 特征
- 不引入高维元素物性向量
- 不改主干 Transformer
- 不把元素改成连续回归输出
- 不改成候选库打分架构
- 不在本版引入不完整样本联合训练

## 13. 成功标准

如果 `v2.0.2` 相比 `v2.0.1` 能在以下指标上取得稳定提升，就说明这条路线有效：

- `route_hit_top3`
- `route_exact_match_top1`
- `adtv_set_f1_top1`

同时不希望明显恶化：

- `n_no_prediction`
- `raw_set_f1_top1`

一句话总结：

`v2.0.2` 的核心不是让模型“输出周期表字段”，而是让模型“在输出元素符号时，按周期表几何接受监督”。
