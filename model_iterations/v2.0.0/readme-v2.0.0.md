# readme-v2.0.0

## 1. 版本目标
- `v2.0.0` 只做最简 Transformer 首版，先把任务定义、数据表示、训练闭环和约束解码跑通。
- 输入：目标晶体化学式 `formula`。
- 输出：一条完整的单晶生长路径 `route`。
- 多条推荐：模型学习 `P(route | formula)`，推理时用 `beam search` 取概率最高的 `Top-3 routes`。
- 本版不讨论复杂联合损失、不讨论后续结构优化。

## 2. 任务定义
- 学习范式：有监督条件序列生成。
- 训练样本单位：`(formula, route)`。
- 同一 `formula` 若存在多条真实生长路径，则在训练集中保留为多条独立样本。
- 模型目标：最大化自回归条件概率 `P(route_tokens | formula_tokens)`。
- 推理目标：从同一个 `formula` 条件下生成多条候选 `route`，按序列概率排序，返回前 `3` 条。

## 3. 数据范围
- `v2.0.0` 首版只使用完整样本做端到端路径生成。
- 原因：先保证路径语法、约束解码和完整监督稳定，再考虑引入不完整样本。
- 原始输入数据格式仍为 JSONL，每行包含：
  - `sample_id`
  - `formula`
  - `method`
  - `reactants`
  - `growth`
- 预处理后分成两层资产：
  - `structure_legal_samples.cleaned.jsonl`
  - `supervised_samples.cleaned.jsonl`
- 其中：
  - `structure_legal` 只要求结构合法，不要求监督完整。
  - `supervised_legal` 是当前完整 route 监督训练所用子集。

## 4. 预处理规范

### 4.1 化学式标准化
- `formula` 与 `reactants内原料` 先做标准化，保证同一种化学式只有一种字符串表示。
- 标准化完成后直接进入 token 化与序列化。

### 4.2 输入 token 化
- 输入端只对 `formula` 做 token 化，不把 `reactants` 或 `adtv` 作为编码器输入。
- `formula` 不按普通字符切分，使用“元素 + 计量”序列。
- 例：
  - `YbInCu4 -> [Yb] [In] [Cu] [4]`
  - `Bi2Sr2Ca2Cu3O10.28 -> [Bi] [2] [Sr] [2] [Ca] [2] [Cu] [3] [O] [10.28]`
- 数据清洗阶段会先把分数计量统一转成小数，因此不允许 `[1/3]` 这类分数字符串 token。
- 计量为 `1` 时不显式输出数字 token。
- 保留括号结构，不在 token 化前手动展开括号。
- 首版允许计量数字直接作为字符串 token。

### 4.3 原料标准化
- 所有 `reactants.n` 先标准化成唯一写法。
- 所有原料需要能够解析出元素集合，生成 `reactant_element_map.json`。
- 该映射在推理阶段用于约束解码。
- route 规范化时，将原料拆成两个角色集合：
  - `raw_reactants`
  - `adtv_reactants`
- 同一化学式在同一角色集合内只保留一次：
  - `raw` 序列内部不允许重复化学式
  - `adtv` 序列内部不允许重复化学式
- 若同一化学式同时承担 `raw` 和 `adtv` 角色，则分别保留在两个集合中。
- 混合物拆分后若在同一角色集合中产生重复化学式，仍按集合语义去重。
- 对常见“名称 -> 化学式”的人工映射，统一维护在 `model_iterations/v2.0.0/data/mappings/reactant_name_to_formula.json`。
- 对“直接丢弃的完整名称词表”与“直接丢弃的子串词表”，分别维护在：
  - `model_iterations/v2.0.0/data/mappings/reactant_drop_exact.json`
  - `model_iterations/v2.0.0/data/mappings/reactant_drop_substrings.json`
- 对“可安全剥离的 reactant 尾缀词表”，统一维护在：
  - `model_iterations/v2.0.0/data/mappings/reactant_trailing_suffixes.json`
- 首版假设：进入训练链路的所有化学式与原料都已在数据处理阶段保证可解析，因此不设计“解析失败兜底分支”。

### 4.4 原料排序规则
- Transformer 输出必须是有序序列，因此原料集合必须在预处理阶段规范成列表。
- 首版排序规则固定如下：
  - 先在角色内部去重，再做排序。
  - `route` 中的原料块始终按 `raw_reactants + adtv_reactants` 串接。
  - 对 `raw_reactants`：
    - 计算该原料覆盖到的目标晶体元素中，最早出现的元素位置。
    - 按该位置升序排序。
    - 若位置相同，按原料标准化字符串字典序排序。
  - 对 `adtv_reactants`：
    - 按原料标准化字符串字典序排序。

### 4.5 数值离散化
- 为了让首版损失统一使用交叉熵，温度和时长都离散化为 token。
- 首版约定：
  - 温度按 `10 C` 分桶。
  - 时长按 `5 h` 分桶。
- 温度桶采用左闭右开区间，token 形式为 `TEMP_BIN_k`。
- 温度范围固定为 `[-50, 3000)` 摄氏度。
- 例如：
  - `TEMP_BIN_85` 表示温度位于 `[800, 810)`。
- 缺失值用 `[NULL]` 表示。

### 4.6 输出序列模板
- Flux:

```text
[BOS] [FLUX]
[REACT] Yb [TYPE] raw [/TYPE] [/REACT]
[REACT] In [TYPE] raw [/TYPE] [/REACT]
[REACT] Cu [TYPE] raw [/TYPE] [/REACT]
[END_REACTS]
<T_s> TEMP_BIN_115 </T_s>
<T_e> TEMP_BIN_85 </T_e>
<dur> [NULL] </dur>
[EOS]
```

- CVT:

```text
[BOS] [CVT]
[REACT] CuO [TYPE] raw [/TYPE] [/REACT]
[REACT] Sb2O3 [TYPE] raw [/TYPE] [/REACT]
[REACT] TeCl4 [TYPE] adtv [/TYPE] [/REACT]
[END_REACTS]
<T_src> TEMP_BIN_105 </T_src>
<T_crys> TEMP_BIN_93 </T_crys>
<dur> DUR_BIN_4 </dur>
[EOS]
```

### 4.7 数据切分
- 训练/验证切分必须按 `formula_std` 分组。
- 禁止同一化学式的不同路径同时出现在 train 和 val。

### 4.8 两层资产定义
- `structure_legal`：
  - `method` 可规范化。
  - `formula` 清洗后可解析。
  - `reactants` 清洗后都为可解析化学式。
  - `reactants` 为规范化后的拼接列表：`raw_reactants + adtv_reactants`。
  - `raw_reactants` 与 `adtv_reactants` 都在各自角色内部完成去重。
  - `growth` 中相关数值字段必须是数值或 `null`。
- `supervised_legal`：
  - 先属于 `structure_legal`。
  - 当前任务要求的温度字段必须有值，且能落到定义好的温度桶。
  - `raw + adtv` 的元素并集必须覆盖目标晶体元素集合。
  - 不额外要求其他字段完整。

## 5. 词表设计
- 特殊 token：
  - `[BOS] [EOS] [PAD] [NULL]`
  - `[FLUX] [CVT]`
  - `[REACT] [/REACT] [TYPE] [/TYPE] [END_REACTS]`
  - `<T_s> </T_s> <T_e> </T_e> <T_src> </T_src> <T_crys> </T_crys> <dur> </dur>`
  - `raw adtv`
- 输入侧 token：
  - 元素 token，如 `[Bi] [Sr] [Cu]`
  - 计量 token，如 `[1] [2] [3] [10.28]`
- 输出侧 token：
  - 原料名 token
  - 温度 token，如 `TEMP_BIN_80`
  - 时长 token，如 `DUR_BIN_4`
- 当前构建策略：
  - `input_vocab` 从 `structure_legal` 的 `formula_tokens` 构建。
  - `input_vocab` 额外强制补齐 `1-99` 的整数 token。
  - `output_vocab` 由两部分共同构建：
    - `supervised_legal` 的完整 `route_tokens`
    - `structure_legal` 中出现过的原料 token

## 6. 模型架构

### 6.1 类型
- 最简 `Transformer encoder-decoder`。

### 6.2 编码器
- 输入：`formula_tokens`
- 建议首版配置：
  - `n_layers = 3`
  - `d_model = 256`
  - `n_heads = 8`
  - `d_ff = 1024`
  - `dropout = 0.1`
- 输出：编码后的条件上下文序列。

### 6.3 解码器
- 输入：已生成的 `route_tokens`
- 结构：
  - masked self-attention
  - cross-attention 到编码器输出
  - 前馈网络
- 输出：每一步下一个 token 的 logits。

### 6.4 嵌入层
- 输入词表和输出词表分别建立 embedding。
- 首版不共享输入/输出 embedding。

## 7. 损失函数
- 首版只使用一种损失：`token-level cross entropy`。
- 训练方式：`teacher forcing`。
- `PAD` 位置不计入损失。
- `[NULL]` 正常参与损失。
- 不加回归头，不加额外辅助损失。
- 可选稳定项：
  - `label_smoothing = 0.1`

## 8. 训练配置
- 优化器：`AdamW`
- 初始学习率：`1e-4`
- `batch_size = 32`
- `dropout = 0.1`
- 早停：基于验证集 token loss
- 首版主监控指标：
  - `val_loss`
  - `val_perplexity`

## 9. 约束解码

### 9.1 约束目标
- 在生成原料块时，保证原料元素并集覆盖目标晶体元素集合。
- 首版不设置任何豁免元素，目标元素必须全部被覆盖。

### 9.2 约束范围
- 约束只作用于原料 token 生成阶段。
- 方法、温度、时长 token 不加约束。

### 9.3 解码状态
- 从目标化学式解析出目标元素集合 `target_elements`。
- 维护当前已覆盖元素集合 `covered`。
- 每生成一个原料 token，就更新 `covered`。

### 9.4 合法 token 规则
- 当尚有未覆盖元素时：
  - 下一个原料 token 只能从“至少覆盖一个未覆盖元素”的候选原料中选择。
  - 此时禁止生成 `[END_REACTS]`。
- 当目标元素全部被覆盖后：
  - 允许生成更多原料。
  - 允许生成 `[END_REACTS]`。
- 原料块最大长度：
  - 不超过“目标晶体元素数量 `+ 2`”。
  - `+2` 用于允许最多两种添加剂。

### 9.5 解码算法
- 首版使用 `beam search`。
- 默认：
  - `beam_size = 10`
  - `num_return_sequences = 3`
- 输出时按内部 `log-prob` 排序，返回 `Top-3 routes`。
- 对外展示概率使用 `Top-3` 内重新归一化后的显示概率。

## 10. 评估指标
- 首版评估只保留最基本、最稳定的指标：
  - `val_loss`
  - `perplexity`
  - `method accuracy`
  - `reactant-set F1`
  - `element coverage rate`
- 其中：
  - `reactant-set F1` 在解析后的原料集合上计算，忽略顺序。
  - `element coverage rate` 在约束解码后应接近 `100%`。
- checkpoint 选择规则：
  - 首版只按 `val_loss` 选择最佳 checkpoint。

## 11. 资产目录
- `model_iterations/v2.0.0/data/raw`
  - 原始输入快照
- `model_iterations/v2.0.0/data/mappings`
  - 清洗规则资产：名称映射、drop 词表、tail suffix 词表
- `model_iterations/v2.0.0/data/cleaned`
  - `structure_legal_samples.cleaned.jsonl`
  - `supervised_samples.cleaned.jsonl`
- `model_iterations/v2.0.0/data/routes`
  - 序列化后的训练样本
- `model_iterations/v2.0.0/data/splits`
  - 按 `formula_std` 分组切分结果
- `model_iterations/v2.0.0/lib/rawLib`
  - `reactant_element_map.json`
  - `legal_raw_reactants.json`
  - `legal_additives.json`
- `model_iterations/v2.0.0/lib/config`
  - 分桶配置
  - 训练配置
- `model_iterations/v2.0.0/features`
  - token id 缓存
  - vocabulary 缓存
- `model_iterations/v2.0.0/models`
  - checkpoint
- `model_iterations/v2.0.0/reports`
  - 训练日志
  - 验证结果

## 12. 开发顺序
1. 做数据标准化与原料排序。
2. 构建 `reactant_element_map.json` 和输入/输出词表。
3. 实现序列化脚本，生成 `formula_tokens` 与 `route_tokens`。
4. 实现 `Transformer encoder-decoder` 数据集与训练循环。
5. 实现带约束的 `beam search` 解码。
6. 完成基础评估与误差检查。

## 13. 当前范围边界
- `v2.0.0` 不处理不完整样本联合训练。
- `v2.0.0` 不做连续数值回归。
- `v2.0.0` 不做复杂多样性采样策略。
