# readme-v2.0.0.1

## 1. 版本目标
- `v2.0.0.1` 是在 `v2.0.0` 基础上的保守升级版。
- 本版不引入元素周期表嵌入，不改 Transformer 主干，不改 route 语法。
- 主要升级目标有两个：
  - 训练数据从“完整 route 监督子集”扩展到“合法数据集”
  - 温度和时长从纯硬分类损失升级为带有桶序关系的 soft ordinal loss
- 本版仍然学习条件序列生成：给定目标化学式 `formula`，输出一条完整单晶生长路径 `route`。

## 2. 任务定义
- 学习范式：有监督条件序列生成。
- 输入：目标晶体化学式 `formula`。
- 输出：完整 route 序列，包括：
  - `method`
  - `raw_reactants`
  - `adtv_reactants`
  - `growth`
- 推理仍使用 beam search 返回 `Top-3 routes`。
- 本版只改变训练数据使用规则、损失定义和验证口径，不改变输出语法和解码 grammar。

## 3. 数据范围与训练资产

### 3.1 原始输入
- 原始数据仍以 `merged_all.jsonl` 为起点。
- `v2.0.0.1` 必须在本目录内独立完成清洗、切分、训练和评估。
- 不直接复用 `v2.0.0` 的运行时产物作为正式资产来源。

### 3.2 三个训练集合
- `S_legal`
  - 指所有 `structure_legal` 样本。
  - 这些样本满足：`method` 可规范化、`formula` 可解析、`reactants` 可解析、`growth` 结构合法。
- `S_trainable`
  - 指 `S_legal` 中可以闭合成完整 route 语法序列的样本。
  - 即使某个温度或时长字段不参加数值监督，该样本仍需能生成合法 `route_tokens`。
  - 这里“可闭合”的工程定义固定为：
    - `method` 已知后，growth slot 的数量和类型就是固定的
    - 每个 growth slot 只要能被序列化成“一个数值桶 token”或 `[NULL]`，该样本就仍视为可闭合
    - `invalid` 字段不必然导致丢样本；若它仍可被 `[NULL] + ignore` 吸收且 route 语法保持闭合，则该样本仍属于 `S_trainable`
- `S_route`
  - 指 `S_trainable` 中满足 `reactant_covers_target = true` 的高置信样本。
  - 只有这批样本参与完整 raw/adtv 组合监督。

### 3.3 训练使用规则
- `S_trainable` 是本版主训练池。
- `S_route` 是 route 组成监督子集。
- `method`、growth wrapper 和可监督的温度/时长字段，可以在 `S_trainable` 上训练。
- raw/adtv 组成监督只在 `S_route` 上启用。
- 这样可以利用合法数据集扩大训练覆盖面，同时避免把不完整 route 当成强正例。

### 3.4 数据切分
- 切分基准固定为 `S_trainable`，而不是旧版的 `supervised_legal`。
- 训练/验证切分必须按 `formula_std` 分组。
- 禁止同一化学式的不同路径同时出现在 train 和 val。
- 切分后应形成四份逻辑资产：
  - `train.legal`
  - `val.legal`
  - `train.route`
  - `val.route`
- 其中：
  - `train.legal / val.legal` 来自 `S_trainable`
  - `train.route / val.route` 是对应 split 中属于 `S_route` 的子集

## 4. 预处理规范

### 4.1 化学式标准化
- 沿用 `v2.0.0` 的公式标准化规则。
- `formula` 清洗后统一为 `formula_std`。
- 保留括号、子群系数和标准元素顺序。

### 4.2 原料标准化
- 沿用 `v2.0.0` 的原料清洗、去重和排序规则。
- `raw_reactants` 与 `adtv_reactants` 在各自角色内部去重。
- 同一化学式若同时作为 `raw` 和 `adtv`，允许在两个角色中分别保留。

### 4.3 输入 token 化
- 输入端仍只对 `formula_tokens` 做 token 化。
- 输入 token 结构与 `v2.0.0` 保持一致：
  - 元素 token
  - 计量 token
- `input_vocab` 继续强制补齐 `1-99` 的整数 token。

### 4.4 输出序列模板
- 输出 route 语法与 `v2.0.0` 保持一致。
- 仍使用 method、reactant block、growth block 的 token 序列化形式。
- 本版不修改解码 grammar。

### 4.5 数值离散化
- 温度和时长仍保留桶化 token 体系。
- 但损失不再把温度/时长视作纯硬分类。
- 数值字段的预处理状态必须在清洗阶段先明确，不允许训练时临时猜测。

### 4.6 数值字段四种状态
- 对每个温度或时长字段，清洗阶段固定判定其状态为以下四类之一：
  - `numeric_in_range`
    - 原始数值存在，且能落入当前桶范围
  - `null`
    - 原始字段确实缺失
  - `numeric_out_of_range`
    - 原始数值存在，但超出当前桶范围
  - `invalid`
    - 原始字段无法可靠解析
- 这些状态将决定 route 序列化形式和 loss mask。

## 5. 词表设计
- 特殊 token、method token、reactant token、growth token 的总体体系不变。
- `input_vocab` 仍从合法公式 token 构建。
- `output_vocab` 仍从合法 route token 和原料 token 构建。
- 本版不新增元素周期表属性 token。
- 本版新增的是“loss 子空间”定义，不新增额外 surface token。

## 6. 模型架构
- 沿用 `v2.0.0` 的最简 Transformer encoder-decoder。
- 不引入额外 encoder/decoder 分支。
- 不引入元素属性头。
- 不引入回归头。
- 不改 beam search 约束解码状态机。

## 7. 监督标签设计

### 7.1 目标序列
- 所有 `S_trainable` 样本都必须生成完整 `route_tokens`。
- 即使某个数值字段不参加数值监督，也必须保持 route 语法闭合。

### 7.2 loss tag 序列
- 对每个样本，需要生成一个与 `tgt_out_ids` 对齐的 `loss_tag_seq`。
- `loss_tag_seq` 不与 `route_tokens` 原序列对齐，也不与 `tgt_in_ids` 对齐，而是严格与 decoder 的监督目标 `tgt_out_ids` 对齐。
- 因此：
  - 不存在“预测 `[BOS]`”这个位置
  - 第一个被预测的位置是 method token
  - 该位置必须被标记为 `scaffold`
- `loss_tag_seq` 的合法标签固定为：
  - `scaffold`
  - `react`
  - `temp_numeric`
  - `temp_null`
  - `dur_numeric`
  - `dur_null`
  - `ignore`

### 7.3 各标签定义
- `scaffold`
  - 指所有非 reactant 内容、非温度值 token、非时长值 token 的预测位置
  - 包括：
    - method token
    - growth wrapper token
    - route 语法 token
    - `[EOS]`
- `react`
  - 指 reactant block 内的所有预测位置
  - 包括：
    - `[REACT]`
    - reactant name
    - `[TYPE]`
    - `raw / adtv`
    - `[/TYPE]`
    - `[/REACT]`
    - `[END_REACTS]`
  - 只有样本属于 `S_route` 时，这些位置才标记为 `react`
  - 否则 reactant block 的对应位置全部标记为 `ignore`
- `temp_numeric`
  - 指温度值位置，且原始状态为 `numeric_in_range`
- `temp_null`
  - 指温度值位置，且原始状态为 `null`
- `dur_numeric`
  - 指时长值位置，且原始状态为 `numeric_in_range`
- `dur_null`
  - 指时长值位置，且原始状态为 `null`
- `ignore`
  - 指不参与任何损失的位置
  - 典型场景：
    - 弱样本的整个 reactant block
    - `numeric_out_of_range` 的 temp/dur 值位置
    - `invalid` 的 temp/dur 值位置

### 7.4 数值字段的序列化规则
- `numeric_in_range`
  - 序列化为对应 `TEMP_BIN_k` 或 `DUR_BIN_k`
  - 对应 loss tag 为 `temp_numeric` 或 `dur_numeric`
- `null`
  - 序列化为 `[NULL]`
  - 对应 loss tag 为 `temp_null` 或 `dur_null`
- `numeric_out_of_range`
  - 为了保持语法闭合，序列化仍写 `[NULL]`
  - 但 loss tag 必须是 `ignore`
  - 不能把“超范围数值”误教成“真实缺失”
- `invalid`
  - 若字段仍能保持 route 语法闭合，则序列化为 `[NULL]` 且标记 `ignore`
  - 若字段导致 route 无法闭合，则该样本不进入 `S_trainable`

## 8. 损失函数

### 8.1 总体分解
- 本版总损失固定为：

\[
L = L_{scaffold} + \lambda_{react} L_{react} + \lambda_{temp} L_{temp} + \lambda_{dur} L_{dur}
\]

其中：
- `L_scaffold`
  - method、语法 token、growth wrapper 等非 react、非数值位的普通 CE
- `L_react`
  - reactant block 的普通 CE，仅对 `S_route` 启用
- `L_temp`
  - 温度 slot 的 soft ordinal loss
- `L_dur`
  - 时长 slot 的 soft ordinal loss

### 8.2 `L_scaffold`
- 所有 `loss_tag = scaffold` 的位置参与该项损失。
- 损失形式：普通 token-level cross entropy。
- 概率空间：full output vocab。

### 8.3 `L_react`
- 所有 `loss_tag = react` 的位置参与该项损失。
- 损失形式：普通 token-level cross entropy。
- 概率空间：full output vocab。
- 只在 `S_route` 样本上启用。

### 8.4 温度子空间
- 温度损失不在 full vocab 上定义。
- 温度 slot 的概率子空间固定为：

\[
V_{temp} = \{\text{全部 } TEMP\_BIN_k\} \cup \{[NULL]\}
\]

- 也就是说，温度位置上的 token 不与 reactant token、method token、语法 token 竞争。

### 8.5 时长子空间
- 时长损失不在 full vocab 上定义。
- 时长 slot 的概率子空间固定为：

\[
V_{dur} = \{\text{全部 } DUR\_BIN_k\} \cup \{[NULL]\}
\]

### 8.6 温度 soft ordinal loss
- 对于 `loss_tag = temp_numeric` 的位置：
  - 先从 full logits 中抽取 `V_temp` 子空间 logits
  - 再在数值桶子集上定义条件概率分布
- 设真实温度桶为 `k*`，定义软目标分布：

\[
q^{soft}_{temp}(k \mid k^*) =
\frac{\exp(-|k-k^*| / \tau_{temp})}
{\sum_{j}\exp(-|j-k^*| / \tau_{temp})}
\]

- 再将该软分布与 one-hot 真值桶混合：

\[
q^{mix}_{temp}(k \mid k^*) =
(1-\alpha_{temp}) \delta_{k=k^*} + \alpha_{temp} q^{soft}_{temp}(k \mid k^*)
\]

- 数值温度损失定义为：

\[
L^{num}_{temp} = - \sum_{k \in V^{num}_{temp}} q^{mix}_{temp}(k \mid k^*) \log p_{temp}(k)
\]

- 其中：
  - `V_temp_num` 只包含所有数值温度桶
  - numeric 情况下 `[NULL]` 的目标概率固定为 0
- 对于 `loss_tag = temp_null` 的位置：
  - 不使用 soft 分布
  - 直接在 `V_temp` 上对 `[NULL]` 做硬 CE
  - 这里的概率空间仍然是完整 `V_temp`
  - 也就是说，模型必须显式区分“真缺失 `[NULL]`”与“错误预测到某个数值桶”
- `L_temp` 是所有 `temp_numeric` 和 `temp_null` 位置的 mean。

### 8.7 时长 soft ordinal loss
- 时长损失与温度完全镜像。
- 对于 `loss_tag = dur_numeric` 的位置，设真实时长桶为 `j*`，定义：

\[
q^{soft}_{dur}(j \mid j^*) =
\frac{\exp(-|j-j^*| / \tau_{dur})}
{\sum_{m}\exp(-|m-j^*| / \tau_{dur})}
\]

\[
q^{mix}_{dur}(j \mid j^*) =
(1-\alpha_{dur}) \delta_{j=j^*} + \alpha_{dur} q^{soft}_{dur}(j \mid j^*)
\]

- 数值时长损失定义为：

\[
L^{num}_{dur} = - \sum_{j \in V^{num}_{dur}} q^{mix}_{dur}(j \mid j^*) \log p_{dur}(j)
\]

- 对于 `loss_tag = dur_null` 的位置：
  - 直接在 `V_dur` 上对 `[NULL]` 做硬 CE
  - 这里的概率空间仍然是完整 `V_dur`
  - 也就是说，模型必须显式区分“真缺失 `[NULL]`”与“错误预测到某个时长桶”
- `L_dur` 是所有 `dur_numeric` 和 `dur_null` 位置的 mean。

### 8.8 归一化方式
- `L_scaffold / L_react / L_temp / L_dur` 都按各自位置集合取 mean。
- 不采用全序列统一求和后再混合的方式。
- `epoch` 级别的 train/val loss 必须按整轮累计分子/分母后再求 mean。
- 禁止使用“batch mean 再对 batch 平均”的统计口径作为正式验证指标。

### 8.9 label smoothing
- `L_scaffold` 和 `L_react` 可以继续沿用普通 CE 的 label smoothing。
- `L_temp` 和 `L_dur` 不额外施加 label smoothing。
- 原因是 `q_mix` 本身已经是软目标分布。
- 验证阶段所有损失都不额外加 label smoothing。

### 8.10 第一轮默认超参数
- `lambda_react = 1.0`
- `lambda_temp = 0.5`
- `lambda_dur = 0.5`
- `alpha_temp = 0.2`
- `alpha_dur = 0.2`
- `tau_temp = 1.0`
- `tau_dur = 1.0`

说明：
- `react` 仍是主任务，因此不降权。
- `temp/dur` slot 数量少于 route token 数量，初始权重应更保守。
- `alpha = 0.2` 表示保守软化，不显著削弱 exact-bin 约束。

## 9. 训练配置与 checkpoint 选择
- 优化器：`AdamW`
- 基础学习率：`1e-4`
- `batch_size = 32`
- `dropout = 0.1`
- 训练和验证都应同时输出以下统计：
  - `train_loss`
  - `val_loss_legal`
  - `val_loss_route`
  - `val_scaffold`
  - `val_react`
  - `val_temp`
  - `val_dur`
- 其中：
  - `val_loss_legal` 在 `val.legal` 上计算
  - `val_loss_route` 在 `val.route` 上计算
- best checkpoint 选择规则固定为：
  - 主排序键：`val_loss_route`
  - 第一 tie-break：`val_loss_legal`
  - 第二 tie-break：更早的 epoch
- 原因：最终目标是完整 route 预测，而不是弱样本上的局部 method/growth 拟合。

## 10. 约束解码
- 约束解码规则与 `v2.0.0` 保持一致。
- 原料生成阶段仍要求覆盖目标元素集合。
- 推理阶段仍返回按概率排序的 `Top-3 routes`。
- 本版不改变 beam search 的语法状态机。

## 11. 评估指标
- decode 级 route 评估默认且只允许在 `val.route` 上做。
- `val.legal` 不用于：
  - `route_exact_match_top1`
  - `route_hit_top3`
  - `raw_set_f1_top1`
  - `adtv_set_f1_top1`
- route 级主指标仍然是：
  - `route_exact_match_top1`
  - `route_hit_top3`
  - `method_accuracy_top1`
  - `raw_set_f1_top1`
  - `adtv_set_f1_top1`
- 温度与时长新增四个辅助指标：
  - `temp_bin_accuracy`
  - `temp_within_one_bin_accuracy`
  - `dur_bin_accuracy`
  - `dur_within_one_bin_accuracy`
- 对于原始状态为 `numeric_out_of_range` 的温度/时长字段：
  - 不进入 `temp_bin_accuracy / temp_within_one_bin_accuracy`
  - 不进入 `dur_bin_accuracy / dur_within_one_bin_accuracy`
  - 也不应被计为数值预测错误
- 对于原始状态为 `invalid` 且被 `[NULL] + ignore` 吸收的字段：
  - 同样不进入 temp/dur 数值评估
- 若后续要和 `v2.0.0` 比较，仍以 route 级别指标为主，不把温度/时长局部指标作为唯一目标。

## 12. 工程折中
- 对于 `S_route` 之外的弱样本：
  - reactant block 虽然不计 `L_react`
  - 但在 teacher forcing 下仍会作为 decoder 上下文输入
- 这是本版接受的最小改动工程折中。
- 若后续发现弱样本上下文显著污染 growth 学习，再在后续版本处理 partial target 或辅助头。

## 13. 目录独立性
- `v2.0.0.1` 必须作为独立版本目录维护。
- 该目录中的数据、资产、报告、模型文件都应在本目录内生成和读取。
- 代码可以从 `v2.0.0` 复制起步，但后续版本号、路径、报告名都应切换到本目录。

## 14. 待敲定项
- `tau_temp` 和 `tau_dur` 的最终取值是否需要进一步调小或调大。
- `lambda_temp / lambda_dur` 是否需要从 `0.5` 继续下调。
- `numeric_out_of_range` 样本占比是否高到需要扩桶范围，而不是仅仅做 `ignore`。
- `val_loss_route` 之外是否还需要增加 route-level early-stop safeguard。

## 15. 本版非目标
- 不引入元素周期表嵌入。
- 不引入 Magpie 特征。
- 不改 Transformer 主干。
- 不改 route 语法。
- 不引入回归头。
- 不在本版做候选库打分式训练。

## 16. 成功标准
- 与 `v2.0.0` 相比，`v2.0.0.1` 至少应在 route 级别指标上不下降：
  - `route_exact_match_top1`
  - `route_hit_top3`
- 若温度/时长 soft ordinal loss 有效，应同时看到：
  - `temp_bin_accuracy` 或 `temp_within_one_bin_accuracy` 提升
  - `dur_bin_accuracy` 或 `dur_within_one_bin_accuracy` 提升
  - route 级指标不被拖累
- 若 route 级指标显著下降，则说明：
  - 合法数据扩展策略仍有噪声
  - 或 `temp/dur` 权重过高
  - 或 `val_loss_route` 口径还需要继续收紧
