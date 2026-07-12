# readme-v3.0.1

- `v3.0.1` 是在 `v3.0.0` 架构基础上的“任务对齐修正版”。
- 本版不重做表示层，不改“元素属性对象序列 + candidate scoring”的主路线。
- 本版只集中修正三件事：
  - `loss`
  - `checkpoint`
  - `route assembler`

## 1. 版本目标
- `v3.0.1` 的目标不是继续沿用 `v2.0.0` 的“化学式 token -> route token”纯序列生成范式，而是把所有化学式相关字段统一升级为**元素属性对象序列表示**。
- 本版要解决的核心问题是：
  - `v2.0.0` 仍让模型从元素代号字符串中间接学习周期表规律，这部分属于确定性映射，学习它是在浪费监督资源；
  - `v3.0.1` 要把周期表先验直接写进输入/候选表示，让模型真正学习“元素属性组合 -> 生长路线选择”的经验映射。
- 本版坚持保留 `Transformer`，但其职责收缩并明确为：
  - 对目标晶体的**元素属性对象序列**进行编码；
  - 学习元素之间、计量之间的组合关系；
  - 不再承担 `raw/adtv` 化学式 token 的直接生成。

## 2. 相对于 v2.0.0 的总变化

### 2.1 保留的内容
- 保留 `v2.0.0` 的数据清洗规则与资产边界：
  - `structure_legal_samples.cleaned.jsonl`
  - `supervised_samples.cleaned.jsonl`
  - `reactant_element_map.json`
  - `legal_raw_reactants.json`
  - `legal_additives.json`
- 保留按 `formula_std` 分组的 `train / val` 切分方式。
- 保留温度与时长的分桶分类逻辑。
- 保留 route 身份定义：
  - `method`
  - `raw_set`
  - `adtv_set`
- 保留元素覆盖、长度限制、去重、Top-3 输出等硬约束与后处理逻辑。
- 保留与 `v2.0.0` 相同的核心评估指标，以便直接比较版本收益。

### 2.2 替换的内容
- `v2.0.0` 中的目标晶体输入主要是 `formula_tokens`；`v3.0.1` 中目标晶体输入改为：
  - `元素属性对象序列 + 计量信息`
- `v2.0.0` 中 `raw/adtv` 主要通过 route token 自回归生成；`v3.0.1` 中改为：
  - 合法候选库中的属性化 candidate 打分
  - 在硬约束下组装 route
- `v2.0.0` 是 `encoder-decoder seq2seq`；`v3.0.1` 改为：
  - `Transformer encoder` 编码 target
  - `candidate scorer` 预测 `raw/adtv`
  - `structured route assembler` 组装 Top-3

## 3. 任务口径
- `v3.0.1` 的任务口径固定为：
  - **不再让模型学习“元素代号 -> 元素属性”的确定性映射；**
  - **直接把元素属性先验嵌入化学式相关字段；**
  - **让模型学习目标晶体属性组合与生长路线选择之间的经验统计映射。**
- 因此，本版明确区分两层：
  - 先验/规则层：
    - 元素身份与属性
    - 计量信息
    - 合法 `raw/adtv` 候选库
    - 元素覆盖约束
    - route 长度与去重约束
  - 模型学习层：
    - `method`
    - `raw` 候选偏好
    - `adtv` 候选偏好
    - 温度桶
    - 时长桶

## 4. 化学式字段的统一表示

### 4.1 总原则
- 所有进入模型的化学式相关字段都不再以元素代号 token 为主表示。
- 它们统一改写为：
  - **元素属性对象序列**
  - **计量信息**
- 模型外仍保留标准化化学式字符串，用于：
  - 数据清洗
  - 资产索引
  - 候选库管理
  - route 展示
  - 评估与回写
- 模型内不再把 `Na`、`K`、`Cl` 这类元素字符串当作训练主载体。

### 4.2 单个元素对象的字段
- `v3.0.1` 中一个元素对象至少包含：
  - `Z`：原子序数
  - `period`：周期
  - `group`：族
  - `block`：`s/p/d/f`
  - `electronegativity`
  - `valence_electrons`：采用化学上常用的价电子数口径
  - `radius`：原子半径
  - `amount`：该元素在当前公式中的计量
  - `fraction`：该元素在当前公式中的原子分数
- 说明：
  - `Z` 是精确身份锚点，不能省略；
  - 其余属性用于表达周期表相近性与化学相容性；
  - 计量信息属于对象自身，而不是独立数字 token。

### 4.3 化学式的对象序列表示
- 一个化学式被表示为若干元素对象的有序序列。
- 例：`NaCl` 不再表示为 `[Na] [Cl]`，而是表示为两个对象：
  - `obj(Na): {Z=11, group=1, period=3, ..., amount=1, fraction=0.5}`
  - `obj(Cl): {Z=17, group=17, period=3, ..., amount=1, fraction=0.5}`
- 序列顺序必须与标准化化学式中元素的出现顺序一致，才能保证对象序列可逆映射回标准化化学式。
- 计量信息必须与标准化化学式中的计量一致，不允许再引入新的重写规则。
- 本版要求：
  - 对象序列 + 计量信息 + 规范排序
  - 必须唯一确定一个合法标准化化学式。

### 4.4 不单独引入全局组成统计特征
- `v3.0.1` 不单独引入 `Magpie` 式全局组成统计 token。
- 原因：
  - 全局组成统计量由“元素属性对象序列 + 计量信息”唯一确定；
  - 在信息层面是派生量，不是必需输入；
  - 额外引入全局统计 token 会增加表示冗余。
- 结论：
  - `v3.0.1` 的最小表示只保留对象序列，不单独增加全局组成统计 token。

## 5. 数据资产与预处理

### 5.1 输入数据来源
- `v3.0.1` 必须从版本私有的原始合并文件重新清洗，不能直接复用 `v2.0.0` 已生成的 cleaned 资产。
- `v3.0.1` 的原始输入快照应放在：
  - `model_iterations/v3.0.1/data/raw/merged_all.jsonl`
- 清洗逻辑可以复用 `v2.0.0` 的代码实现，但 `v3.0.1` 必须独立生成自己的：
  - `structure_legal`
  - `supervised`
  - candidate 库
  - 对象化表示资产
- 这一点的目的，是保证每个版本的数据产物彼此独立、可重放、可追溯。

### 5.2 新增对象化资产
- `target_formula_object_sequences`
  - 每条样本的目标晶体对象序列表示
- `legal_raw_candidate_object_sequences`
  - 合法 `raw` 候选库对象序列表示
- `legal_adtv_candidate_object_sequences`
  - 合法 `adtv` 候选库对象序列表示
- 每个对象序列资产都必须保留：
  - 原始化学式字符串键
  - 对应的对象序列
  - 用于解码回化学式的稳定映射

### 5.3 对象序列的唯一解码
- 对于合法 `raw/adtv` 候选库，本版要求：
  - 每个 candidate 的对象序列表示可唯一映射回合法标准化化学式；
  - 推理阶段 route assembler 输出的仍然是化学式字符串，而不是对象张量。
- 也就是说：
  - 训练和打分在属性空间；
  - 对外展示和评估仍回到字符串空间。

### 5.4 静态 candidate descriptor
- `v3.0.1` 中每个合法 `raw/adtv` candidate 都需要一个**静态 descriptor**，用于：
  - 计算未标注样本与正例样本之间的连续相似度；
  - 在训练阶段稳定定义 `sim_max(c)`；
  - 避免让未标注样本权重依赖模型训练过程中的动态隐藏状态。
- 本版固定如下定义：
  - 对 candidate 的对象序列按标准化化学式中的元素顺序展开；
  - 对每个元素对象取字段：
    - `Z`
    - `period`
    - `group`
    - `block_onehot`
    - `electronegativity`
    - `valence_electrons`
    - `radius`
    - `amount`
    - `fraction`
  - 将以上字段拼接为元素对象向量；
  - 再按固定最大长度 `max_formula_elems` 进行 padding；
  - 最终 flatten 成一个定长 descriptor 向量。
- `sim_max(c)` 默认基于该静态 descriptor 的余弦相似度计算。

### 5.5 数值归一化资产
- `v3.0.1` 中对象字段大多是数值型，因此必须统一归一化。
- 本版固定要求：
  - 对连续/有序数值字段计算训练集统计量或固定边界；
  - 归一化参数以独立资产文件落盘；
  - target 与 candidate 必须共享同一套归一化口径。
- 推荐的最小归一化策略：
  - `Z / period / group / valence_electrons / radius / electronegativity / amount / fraction`
  - 统一做固定规则归一化或训练集统计量标准化；
  - `block` 保持 one-hot。

## 6. 模型架构

### 6.1 总体结构
- `v3.0.1` 采用：
  - `Transformer encoder`：编码 target 目标晶体对象序列；
  - `raw scorer`：对合法 `raw` candidates 打分；
  - `adtv scorer`：对合法 `adtv` candidates 打分；
  - `method head`：预测 `Flux / CVT`；
  - `temperature head`：预测温度桶；
  - `duration head`：预测时长桶；
  - `route assembler`：根据 candidate 分数和硬约束组装 Top-3 routes。

### 6.2 target encoder
- 输入：目标晶体的元素属性对象序列。
- 说明：
  - 输入 token 不再是元素代号字符串；
  - 输入 token 是由元素对象字段投影得到的向量序列。
- `Transformer` 的职责是学习：
  - 元素属性之间的相互作用；
  - 不同元素组合与计量搭配的结构模式；
  - 哪些 target 属性模式更偏向某类 `method / raw / adtv`。

### 6.3 candidate 侧表示
- 合法 `raw` / `adtv` 候选也统一表示为对象序列。
- candidate 侧必须进入与 target 一致的**对象属性空间**，但不要求在每个训练 step 对全部 candidate 在线运行一个与 target 同规模的 `Transformer`。
- 工程落地原则：
  - candidate 侧允许使用更轻的编码器或预计算表示；
  - 重点是 candidate 必须在同一对象属性空间中被表示；
  - 不要求 candidate 侧与 target encoder 完全同构。
- 这保证：
  - 目标晶体与候选化学式都在统一属性空间中比较；
  - 工程成本仍可控。

### 6.4 target / candidate 底层对象投影共享
- `v3.0.1` 首版固定如下：
  - target 与 candidate 使用同一套对象字段定义；
  - target 与 candidate 使用同一套数值归一化资产；
  - target 与 candidate 共享底层对象向量投影规则。
- 但在此之上：
  - target 侧继续接 `Transformer encoder`；
  - candidate 侧允许只接轻量 projection tower。
- 这样既保证 target / candidate 处在统一属性空间，又避免 candidate 侧在线编码过重。

### 6.5 不直接生成 raw / adtv 对象序列
- `v3.0.1` 不走“模型直接输出 raw/adtv 的对象序列”这条路线。
- 原因：
  - `raw` / `adtv` 是可变长度集合；
  - 每个 candidate 又是可变长度对象序列；
  - 若直接生成，会引入集合匹配、对象匹配和逐维损失设计，工程复杂度过高。
- 本版改为：
  - 对候选库打分；
  - 在约束下选取和组装 route。

## 7. 输出定义

### 7.1 模型直接输出的字段
- `method logits`
- `raw candidate scores`
- `adtv candidate scores`
- `temperature logits`
- `duration logits`

### 7.2 模型不直接输出的字段
- 模型不直接输出：
  - `raw` 的对象序列
  - `adtv` 的对象序列
  - 完整 route token 序列
- 这些结构由 route assembler 基于 candidate scores 和硬约束生成。

## 8. candidate 打分机制

### 8.1 打分的本质
- candidate 打分本质上仍然是在量化“target 与 candidate 的相容性/差异性”。
- 但这种差异不是人工逐维重建误差，而是：
  - **在属性空间中学习一个任务相关的相容性函数。**
- 因此本版学习的不是：
  - “预测一个对象，再逐维与真值对象比差异”；
- 而是：
  - “给定 target，这个 candidate 该不该高分”。

### 8.2 近邻规律的体现
- 该机制必须允许模型体现如下规律：
  - 如果 `I2`、`Cl2` 在某类体系中常作为 `adtv`，那么 `Br2` 作为同族卤素分子，也应保留一定潜力；
  - `Br2` 的错误不应与完全无关 candidate 的错误同罚。
- 这要求：
  - candidate 表示必须来自对象属性空间，而不是纯 ID；
  - 监督定义不能把所有未出现 candidate 都视为强负例。

## 9. raw / adtv 的监督语义

### 9.1 不采用“其余全 0”的标准多标签监督
- `v3.0.1` 明确不采用：
  - 正例为 1，所有未出现 candidate 全为 0 的标准多标签监督。
- 原因：
  - 真实数据只提供显式正例；
  - 大量未出现 candidate 实际上是未观测样本 `unlabeled`，并不等于化学上错误。

### 9.2 候选标签分层
- 对 `raw/adtv` 候选，监督语义分为三类：
  - `P`：正例，真实 route 中出现的 candidate
  - `N_rel`：可靠负例，基于规则可明确判定不合适的 candidate
  - `U`：未标注样本，既未出现在真实 route 中，也没有被规则判定为可靠负例
- `U` 的连续相似度定义：
  - 先对 candidate 构造对象属性表示向量 `z(c)`；
  - 再对样本中的正例集合 `P` 计算：
    - `sim_max(c) = max_{p in P} cosine(z(c), z(p))`
  - `sim_max(c)` 作为连续相似度，范围为 `[0, 1]`；
  - `sim_max(c)` 越大，表示该未标注候选越接近真实正例，负惩罚应越弱；
  - `sim_max(c)` 越小，表示该未标注候选越远离真实正例，负惩罚应越强。
- `N_rel` 的可判定规则：
  - 对 `raw` 候选：若其元素集合与目标晶体元素集合完全没有交集，则记为 `N_rel`
  - 对 `adtv` 候选：`v3.0.1` 首版默认不主动构造强负例，即 `N_rel_adtv = ∅`
- 说明：
  - 这一定义是保守的；
  - 其目标是避免把“与真值近似但未被文献记录”的候选当成强负例；
  - 本版不再把未标注样本硬切成 `U_near / U_far` 两个离散子类，而是直接在连续相似度上定义惩罚强弱。

### 9.3 软错误的含义
- 若真实标签是 `I2`，模型给 `Br2` 较高分：
  - 这当然是错误；
  - 但这种错误应比把完全不相关 candidate 打高分受到更弱的惩罚。
- 因此：
  - 相近的未标注候选不是正例；
  - 但也不能被当作与远离真值的未标注候选同等级的强负例。

## 10. 损失函数

### 10.1 method / temperature / duration
- `method loss`：交叉熵
- `temperature loss`：交叉熵
- `duration loss`：交叉熵
- 这三部分保持与 `v2.0.0` 一致的监督语义。

### 10.2 raw / adtv candidate loss
- `raw` 与 `adtv` 不用标准 BCE（其余全 0）。
- 本版采用**分层加权 BCE**：
  - `P`：正例，正常正例损失
  - `N_rel`：强负例，较大负权重
  - `U`：未标注样本，负权重由 `sim_max(c)` 连续决定
- 也就是说：
  - `Br2` 如果与 `I2` 在属性空间中相近，即便被打高分，也会被惩罚；
  - 但其惩罚应明显弱于与 `I2` 完全不相干的 candidate。
  - 因此，未标注样本的负惩罚不是常数，而是 `sim_max(c)` 的递减函数。

### 10.3 本版损失口径
- `raw/adtv` 的监督本质是：
  - `Positive-Unlabeled` 风格监督
  - 外加少量可靠负例
- 因此：
  - 未出现 candidate 不再默认等于强负类；
  - route 推荐器不再被训练成“唯一历史答案复现器”。
- 建议的最小权重形式：
  - `w_neg(c) = w_min + (w_max - w_min) * (1 - sim_max(c))^gamma`
  - 其中：
    - `c in U`
    - `sim_max(c)` 越大，`w_neg(c)` 越小
    - `sim_max(c)` 越小，`w_neg(c)` 越大
  - `w_min / w_max / gamma` 作为超参数，在实验中调节。
- `v3.0.1` 相对于 `v3.0.0` 的实现修正：
  - 不再把所有 candidate 项简单做成一个整体平均 BCE；
  - 改为按 `P / N_rel / U` 分项计算；
  - 正例项单独成损失分量，并在总监督中给予更高优先级；
  - `adtv` 正例项权重高于 `raw`，用于修正 `adtv` 易塌缩为“空集”的问题。

### 10.4 数量约束
- 只减弱未标注候选的负惩罚还不够；
- 否则模型可能把很多近邻 candidate 都抬高。
- 因此本版还需配合一个轻量数量约束，用于限制：
  - 单个样本的高分 `raw` 数量
  - 单个样本的高分 `adtv` 数量
- `v3.0.1` 首版建议采用：
  - “概率总和 / 高分项数量”的轻量正则
- 直观含义：
  - 不要求模型显式预测 `n_raw` 或 `n_adtv`
  - 但要求一个样本上被抬高的 candidate 总量不要明显偏离真实分布
- 这与后处理中的长度限制、coverage 约束共同作用。

### 10.5 checkpoint 选择
- `v3.0.1` 首版 checkpoint 选择规则固定为：
  - 以 route 级指标优先选择最佳模型
- 具体顺序：
  - 主指标：`route_hit_top3`
  - 第一 tie-break：`route_exact_match_top1`
  - 第二 tie-break：`raw_set_f1_top1`
  - 第三 tie-break：`adtv_set_f1_top1`
  - 第四 tie-break：`method_accuracy_top1`
  - 第五 tie-break：`val_total_loss`
- 说明：
  - `val_total_loss` 仍完整记录；
  - 但不再允许温度/时长头主导 checkpoint 选择。

## 11. route 组装

### 11.1 组装输入
- `method` 概率
- `raw` candidate 分数
- `adtv` candidate 分数
- 温度桶分数
- 时长桶分数

### 11.2 硬约束
- `raw + adtv` 元素并集必须覆盖目标晶体元素集合。
- `raw` 内部不重复。
- `adtv` 内部不重复。
- reactants 总数量不超过“目标元素数 `+ 2`”。
- route 去重规则保持与 `v2.0.0` 一致：
  - 同 `method`
  - 同 `raw_set`
  - 同 `adtv_set`

### 11.3 输出
- route assembler 输出：
  - `Top-3 routes`
- 每条 route 最终仍以字符串形式返回：
  - `method`
  - `raw_reactants`
  - `adtv_reactants`
  - `growth`
- 也就是说：
  - 模型内部在属性空间打分；
  - 对外输出仍是标准化化学式 route。

### 11.4 v3.0.1 的组装修正
- `v3.0.1` 不再单纯偏好“最短 coverage 解”。
- 本版改为：
  - 先由 candidate 概率质量估计 `raw` / `adtv` 的期望数量；
  - 再优先搜索接近期望数量的组合，而不是盲目偏向更短集合；
  - 当 `adtv` 总概率质量或 top candidate 概率达到阈值时，优先保留非空 `adtv` 组合；
  - 对 `adtv = []` 增加条件性惩罚，避免默认塌缩为空。
- 目标：
  - 缓解 `raw` 数量系统性偏少；
  - 缓解 `adtv` 近乎全空的问题；
  - 让 route 组装更贴近真实实验路线，而不是只满足 coverage。

## 12. 工程落地策略（相对于 v2.0.0）

### 12.1 可直接复用的模块
- 数据清洗与标准化**代码**
- `structure_legal` / `supervised` 资产生成**逻辑**
- 合法候选库生成**逻辑**
- 元素覆盖与 route 去重**规则实现**
- 训练/验证切分**逻辑**
- 评估脚本**框架**
- 说明：
  - 这里复用的是 `v2.0.0` 的代码思路与实现方式；
  - 不能直接复用 `v2.0.0` 已生成的 cleaned 资产、候选库资产、split 资产；
  - `v3.0.1` 必须从自己的 `model_iterations/v3.0.1/data/raw/merged_all.jsonl` 重新产出完整资产链。

### 12.2 需要重写/新增的模块
- 新增：
  - 元素属性资产表
  - 数值归一化资产
  - 化学式 -> 对象序列转换器
  - candidate 对象化资产生成器
  - candidate 静态 descriptor 资产生成器
  - `Transformer` target encoder
  - `raw scorer`
  - `adtv scorer`
  - route assembler
- 重写：
  - `dataset`
  - `network`
  - `predict`
  - `evaluate` 中与 token 解码强绑定的部分

### 12.3 本版不做的事情
- 不做 route token 自回归解码
- 不做单独的全局组成统计 token
- 不做 raw / adtv 对象序列直接生成
- 不做复杂自监督预训练
- 不做连续回归头
- 不引入外部预训练材料语言模型

## 13. 评估协议
- 保持与 `v2.0.0` 相同的核心指标：
  - `method_accuracy_top1`
  - `raw_set_precision_top1`
  - `raw_set_recall_top1`
  - `raw_set_f1_top1`
  - `adtv_set_precision_top1`
  - `adtv_set_recall_top1`
  - `adtv_set_f1_top1`
  - `route_exact_match_top1`
  - `route_hit_top3`
- 温度与时长指标可继续记录，但不是本版的主要判断目标。

## 14. 开发顺序
1. 固定元素对象字段清单与属性资产来源。
2. 生成 target / `raw` / `adtv` 的对象化表示资产。
3. 生成 candidate 静态 descriptor 与数值归一化资产。
4. 实现 target `Transformer encoder`。
5. 实现 `raw` / `adtv` candidate scorer。
6. 实现分层监督与加权损失。
7. 实现 route assembler。
8. 在 `v2.0.0` 同一验证集上完成对比实验。

## 15. 目录与资产规划
- `model_iterations/v3.0.1/data/raw`
  - `merged_all.jsonl`
- `model_iterations/v3.0.1/data/cleaned`
  - `structure_legal_samples.cleaned.jsonl`
  - `supervised_samples.cleaned.jsonl`
- `model_iterations/v3.0.1/data/objects`
  - `structure_legal_samples.objects.jsonl`
  - `supervised_samples.objects.jsonl`
- `model_iterations/v3.0.1/data/splits`
  - `train.objects.jsonl`
  - `val.objects.jsonl`
- `model_iterations/v3.0.1/lib/chem`
  - `element_property_table.json`
  - `normalization_stats.json`
- `model_iterations/v3.0.1/lib/candidates`
  - `legal_raw_candidates.objects.json`
  - `legal_additives.objects.json`
  - `legal_raw_candidate_descriptors.pt`
  - `legal_additive_candidate_descriptors.pt`
- `model_iterations/v3.0.1/lib/config`
  - `bucket_config.json`
  - `candidate_meta.json`
- `model_iterations/v3.0.1/features`
  - 训练期缓存与特征索引
- `model_iterations/v3.0.1/models`
  - checkpoints
- `model_iterations/v3.0.1/reports`
  - preprocess / train / eval reports

## 16. 待定问题

### [待定-01] 元素属性字段的最终清单与单位
- 当前文档已固定方向，但以下内容仍需拍板：
  - 缺失值或特殊元素的处理策略

### [待定-02] 未标注样本的连续负权重函数
- 当前文档已经固定：
  - 使用 `sim_max(c)` 作为连续相似度
  - 使用 `w_neg(c)` 作为连续负权重
- 但仍需实验确认：
  - `w_min / w_max / gamma` 的取值
  - 是否需要把相似度函数从余弦相似度替换为其他形式

### [待定-03] 数量约束的实现形式
- `v3.0.1` 首版已固定优先采用：
  - “概率总和 / 高分项数量”的轻量正则
- 但仍需实验确认：
  - 正则强度
  - `raw` 与 `adtv` 是否使用不同的稀疏约束系数
  - 是否在后续版本再补充独立数量预测头

## 17. 当前范围边界
- `v3.0.1` 的首要目标是验证：
  - 仅用“元素属性对象序列 + 计量信息”替代元素代号 token；
  - 并用候选打分替代化学式 token 生成；
  - 是否能比 `v2.0.0` 更好地学习目标晶体与 route 之间的映射关系。
- 本版不是终局系统；
- 本版只要求把“周期表先验显式注入 + 属性空间候选打分 + 软错误监督”这三件事第一次闭环跑通。
