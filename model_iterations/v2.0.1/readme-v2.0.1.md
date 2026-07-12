# readme-v2.0.1

## 1. 版本定位
- `v2.0.1` 是从 `v2.0.0` 独立复制出来的分支目录。
- 本目录当前已完整复制 `v2.0.0` 的数据、资产、脚本、目录结构，后续所有升级都只在 `model_iterations/v2.0.1` 内完成。
- `v2.0.1` 的核心目标不是更换主干网络，而是在保留 `v2.0.0` 标准 seq2seq Transformer 闭环的前提下，把“化学式字段”的表示从符号级 token 升级为“结构化元素对象 token”。

## 2. 当前状态
- `v2.0.1` 已复制以下内容：
  - `data/raw`
  - `data/mappings`
  - `data/cleaned`
  - `data/routes`
  - `data/splits`
  - `features`
  - `lib`
  - `src`
  - `models`
  - `reports`
- 其中：
  - `data/*`、`features/*`、`lib/*` 是当前可直接参考和二次改造的基础资产。
  - `models/*`、`reports/*` 中复制过来的结果本质上仍是 `v2.0.0` 基线运行遗留，只能作为参考快照，不能视为 `v2.0.1` 的正式训练结果。
- 当前 `src/train.py`、`src/evaluate.py`、`src/predict.py` 的默认版本路径和默认 `run-name` 已切到 `v2.0.1`。

## 3. v2.0.1 的升级目标
- 保留 `v2.0.0` 的主任务定义：
  - 输入：目标晶体化学式
  - 输出：方法、raw 原料集合、adtv 集合、温度字段、时间字段
- 保留 `v2.0.0` 的主干训练范式：
  - encoder-decoder Transformer
  - teacher forcing
  - token-level cross entropy
  - 约束解码
- 升级的重点仅在“化学式字段的表示方式”：
  - 所有化学式字段先在清洗阶段压成统一的 `canonical formula`。
  - 输入端目标晶体化学式，不再直接用元素符号 token 序列表示。
  - 输出端 raw / adtv 化学式，也不再直接把完整化学式当成一个单独 token。
  - 改为把每个化学式拆成若干“元素对象块”，每个元素对象块由固定字段序列组成。

## 4. 核心判断
- `v2.0.1` 仍使用交叉熵，不切到回归损失。
- 原因：
  - 当前任务本质仍然是“带固定语法的序列生成”，不是纯连续值回归。
  - 方法、结构标记、温度桶、时长桶本身仍然是离散 token。
  - 即使 `group / period / Z / stoich` 看起来是数字，它们在建模上仍然更适合作为有限离散 token。
- 因此：
  - `v2.0.1` 是“结构化 token 升级”
  - 不是“连续向量回归升级”

## 5. 主干架构
- `v2.0.1` 继续沿用 `v2.0.0` 的标准 Transformer 主干：
  - source embedding
  - target embedding
  - positional encoding
  - encoder
  - decoder
  - linear generator
- 不在本版引入：
  - Magpie 连续特征输入
  - 连续属性回归头
  - 多任务软距离损失
  - 不完整样本联合训练

## 6. 化学式字段的新表示

### 6.0 `canonical formula` 作为唯一内部身份
- `v2.0.1` 不再把原始清洗字符串直接作为监督身份。
- `v2.0.1` 对所有化学式字段统一定义一个唯一内部字符串：
  - `canonical formula`
- 一一对应关系定义为：
  - `canonical formula <-> 结构化元素对象序列`
- 不再单独定义 `formula_display`。
- 也就是说：
  - 训练使用 `canonical formula`
  - 预测后组装返回 `canonical formula`
  - 评估使用 `canonical formula`
  - route 去重和候选比较也使用 `canonical formula`
- 原始字符串只存在于原始数据或追溯字段中，不参与 `v2.0.1` 的主监督契约。

### 6.1 元素对象块
- 一个元素对象块固定由以下 4 类字段组成：
  - `GROUP_k`
  - `PERIOD_k`
  - `Z_k`
  - `STOICH_x`
- 推荐固定顺序：
  - `GROUP_k -> PERIOD_k -> Z_k -> STOICH_x`
- 其中：
  - `GROUP_k`：族号 token
  - `PERIOD_k`：周期号 token
  - `Z_k`：原子序数 token
  - `STOICH_x`：该元素在当前化学式中的规范化学计量 token

### 6.2 元素对象块边界
- 为了让输出语法稳定，元素对象块需要明确边界 token。
- 推荐新增：
  - `[ELEM]`
  - `[/ELEM]`
- 一个元素对象块的最小合法片段为：
  - `[ELEM] GROUP_k PERIOD_k Z_k STOICH_x [/ELEM]`

### 6.3 化学式块边界
- 一个 raw 或 adtv 化学式也需要块边界。
- 推荐新增：
  - `[FORMULA]`
  - `[/FORMULA]`
- 在 `v2.0.1` 中，`canonical formula` 已经在清洗阶段完成括号展开、子群乘系数展开、同元素合并和顺序统一。
- 因此公式块内部不再保留括号语法 token。
- 一个化学式块由若干元素对象块直接拼接：
  - `[FORMULA] [ELEM] ... [/ELEM] [ELEM] ... [/ELEM] [/FORMULA]`

### 6.4 输入端表示
- 输入端的目标晶体化学式，按 `canonical formula` 中的元素顺序展开。
- 每个元素展开成一个元素对象块。
- 因此输入序列不再是：
  - `Mn 3 Ga N`
- 而变成类似：
  - `[ELEM] GROUP_7 PERIOD_4 Z_25 STOICH_3 [/ELEM] [ELEM] GROUP_13 PERIOD_4 Z_31 STOICH_1 [/ELEM] [ELEM] GROUP_15 PERIOD_2 Z_7 STOICH_1 [/ELEM]`

### 6.5 输出端表示
- 输出端 route 序列继续保留 `v2.0.0` 的高层语法：
  - `[BOS]`
  - 方法 token
  - 若干 reactant 块
  - 温度字段
  - 时长字段
  - `[EOS]`
- 但每个 reactant 的“名字”不再是一个完整化学式 token，而改为一个化学式块。
- 即：
  - 原先：`[REACT] PbO [TYPE] raw [/TYPE] [/REACT]`
  - 升级后：`[REACT] [FORMULA] ... [/FORMULA] [TYPE] raw [/TYPE] [/REACT]`

### 6.6 `canonical formula` 的清洗契约
- 所有参与建模的化学式字段统一执行以下标准化流程：
  - 空白与 Unicode 规范化
  - 分数字符串转标准小数
  - 括号与子群乘系数完全展开
  - 同元素在全式范围内合并求和
  - 按 `v2.0.1` 固定排序规则重排元素顺序
  - 输出为唯一 `canonical formula`
- 结果要求：
  - 不保留括号
  - 不保留子群乘系数
  - 不保留重复元素块
  - 相同组成在 `v2.0.1` 中只允许一种内部字符串表示
- 说明：
  - 这里的“相同组成”指在 `v2.0.1` 计量精度规则下相同。
  - `v2.0.1` 不再追求“原始括号写法可逆”，只追求 `canonical formula` 可逆。

## 7. 周期表字段的工程口径

### 7.1 Z
- `Z` 取标准原子序数。
- token 形式：
  - `Z_1` 到 `Z_118`

### 7.2 period
- `period` 取标准周期号。
- token 形式：
  - `PERIOD_1` 到 `PERIOD_7`

### 7.3 group
- `group` 优先取标准 IUPAC 族号。
- 对族信息缺失或不稳定的元素，统一落到：
  - `GROUP_0`
- 因此 token 范围定义为：
  - `GROUP_0` 到 `GROUP_18`

### 7.4 一致性约束
- 尽管 `GROUP / PERIOD / Z` 都会进入 token 序列，三者不能被视为独立自由变量。
- 训练数据中三者由元素唯一确定，不允许不一致。
- 解码时必须增加一致性检查：
  - 给定 `Z_k`，`GROUP_k` 和 `PERIOD_k` 必须与元素表一致。
- 不满足一致性的候选元素对象块，直接判为非法。

### 7.5 `canonical formula` 的元素排序规则
- `v2.0.1` 使用固定、可实现的元素排序规则，而不是继续保留原始化学式里的任意书写顺序。
- 排序分两步：
  - 第一步：把元素分成两个块：
    - `front block`：除 `H, B, C, N, P, O, S, Se, Te, F, Cl, Br, I` 外的所有元素
    - `tail block`：`H, B, C, N, P, O, S, Se, Te, F, Cl, Br, I`
  - 第二步：分别在两个块内做固定排序。
- `front block` 的排序键为：
  - 先按化学计量从大到小
  - 再按原子序数从小到大
- `tail block` 的排序键为固定优先级：
  - `B -> C -> N -> H -> P -> O -> S -> Se -> Te -> F -> Cl -> Br -> I`
  - 同一元素不会重复出现，因此不再需要次级排序
- 最终 `canonical formula` 为：
  - `front block` 排序结果
  - 再接 `tail block` 排序结果
- 这个规则的目标是：
  - 修正明显反常的写法，如 `ClNa -> NaCl`
  - 保持氧化物、卤化物、硫化物等常见终端阴离子元素出现在尾部
  - 给出稳定唯一的内部顺序
- 说明：
  - 该规则的优先级是“唯一、稳定、可实现”，不是逐条复刻所有人类化学习惯写法。
  - 因此少数复杂体系的 `canonical formula` 可能与论文常见排布不同，但在 `v2.0.1` 内部必须唯一。

## 8. 化学计量 token 方案

### 8.1 基本原则
- `STOICH_x` 必须使用共享词表。
- 该词表不能只来自目标晶体公式。
- 该词表应来自 `structure_legal` 中所有化学式字段：
  - `formula_std`
  - `raw`
  - `adtv`

### 8.2 计量规范化
- 化学计量 token 使用规范化后的字符串值。
- 规范化要求：
  - 分数字符串在清洗阶段已转小数
  - 同一数值只能保留一种 canonical 字符串形式
  - 训练输入和训练输出共用同一套 `STOICH_x` token 词表

### 8.2.1 子群展开与元素合并的计量计算规则
- `v2.0.1` 在清洗阶段必须先做公式展开，再做对象化。
- 计量计算口径固定为：
  - 先把所有分数字符串转为规范小数字符串
  - 再用十进制定点口径做乘法和加法
  - 先完整展开子群乘系数
  - 再在全式范围内对同元素求和
- 例如：
  - `Pb(Zn1/3Nb2/3)0.91Ti0.09O3`
  - 先转分数为小数
  - 再展开为：
    - `Pb1`
    - `Zn0.303333`
    - `Nb0.606667`
    - `Ti0.09`
    - `O3`
- 这里不保留括号结构，只保留展开后的合并结果。

### 8.2.2 计量精度规则
- `v2.0.1` 的 `canonical formula` 计量精度固定为：
  - 小数点后最多 6 位
- 规则如下：
  - 所有乘法、加法先做完整计算
  - 最终对每个元素的总计量做一次统一舍入
  - 舍入规则为 `round half up`
  - 舍入后去掉多余尾零
  - 若最终为整数，则按整数写出
- 例如：
  - `0.500000 -> 0.5`
  - `1.000000 -> 1`
  - `0.30333303 -> 0.303333`

### 8.2.3 不做整体约分
- `v2.0.1` 不做全式整体约分。
- 例如：
  - `N2` 不变成 `N`
  - `H2O2` 不变成 `HO`
- 原因：
  - 不同前驱体和添加剂的真实化学身份不能被整体约分抹平。

### 8.3 强制补齐
- 除结构合法资产中真实出现的计量值外，词表还需要强制补齐：
  - `1-99` 的整数计量

### 8.4 关于 `1`
- 化学式字符串的标准写法中可以省略 `1`。
- 但在结构化元素对象表示中，为保持字段固定和语法稳定，`STOICH_1` 建议显式保留。

### 8.5 `canonical formula` 的字符串写法
- `canonical formula` 中元素的计量写法定义为：
  - 计量为 `1` 时省略
  - 计量不为 `1` 时显式写出
- 例如：
  - `Na1Cl1 -> NaCl`
  - `Ti1O2 -> TiO2`
- 但在对象化 token 序列中：
  - `STOICH_1` 仍然显式保留
- 因此：
  - `canonical formula` 是紧凑字符串表示
  - `formula object sequence` 是显式字段表示

## 9. 数据来源与版本独立性
- `v2.0.1` 必须从本目录自己的原始数据重新清洗和构建资产。
- 原始输入文件应位于：
  - `model_iterations/v2.0.1/data/raw/merged_all.jsonl`
- `v2.0.1` 可以复用 `v2.0.0` 的代码逻辑思路，但不能直接依赖 `v2.0.0` 目录下的资产作为训练输入。
- `v2.0.1` 的 preprocess 需要在本目录内新增或重写以下建模字段：
  - `formula_canonical`
  - `formula_object_tokens`
  - `reactant.name_canonical`
  - `reactant.formula_object_tokens`
- 当前复制进来的以下资产只是启动快照：
  - `data/cleaned/*`
  - `data/routes/*`
  - `data/splits/*`
  - `features/*`
  - `lib/rawLib/*`
  - `lib/config/*`
- 等 `v2.0.1` 的 preprocess 升级完成后，上述资产都应在本目录内重新生成。

## 10. 需要新增或重建的资产

### 10.1 周期表映射资产
- 新增建议文件：
  - `model_iterations/v2.0.1/lib/config/element_table.json`
- 内容至少包括：
  - `symbol`
  - `Z`
  - `group`
  - `period`

### 10.2 化学计量词表资产
- 新增建议文件：
  - `model_iterations/v2.0.1/lib/config/stoich_vocab.json`
- 作用：
  - 显式记录所有合法 `STOICH_x` token 及其原始数值字符串

### 10.3 公式对象元数据资产
- 新增建议文件：
  - `model_iterations/v2.0.1/lib/config/formula_object_schema.json`
- 作用：
  - 固定 `canonical formula` 的清洗契约
  - 固定元素排序规则
  - 固定计量精度与字符串规则
  - 固定元素对象块字段顺序
  - 固定合法边界 token
  - 固定 `GROUP / PERIOD / Z / STOICH` 的编码规则

## 11. 脚本升级范围

### 11.1 `src/preprocess.py`
- 需要升级为：
  - 从 `v2.0.1/data/raw/merged_all.jsonl` 独立清洗
  - 对 `formula / raw / adtv` 全部生成唯一 `canonical formula`
  - 执行括号展开、元素合并、顺序统一和计量规范化
  - 从结构合法资产中抽取全部化学式字段的计量值
  - 生成新的结构化输入序列
  - 生成新的结构化 route 输出序列
  - 重建 `input_vocab.json` / `output_vocab.json`
  - 重建 `element_table.json` / `stoich_vocab.json` / `formula_object_schema.json`

### 11.2 `src/dataset.py`
- 需要改为读取：
  - 结构化输入 token 序列
  - 结构化输出 token 序列
- 数据加载范式本身不需要改。

### 11.3 `src/network.py`
- 主干可以不改。
- `v2.0.1` 的重点不是改网络结构，而是改 token 语法和词表。

### 11.4 `src/predict.py`
- 需要新增：
  - 化学式块解析器
  - 元素对象块解析器
  - `GROUP / PERIOD / Z` 一致性校验
  - 结构化对象序列到 `canonical formula` 字符串的组装逻辑
- 预测后继续保留物理约束过滤：
  - `raw + adtv` 元素覆盖目标元素
  - raw 种类数不超过 `目标元素数 + 2`
  - adtv 种类数约束
  - route 去重
  - 只展示最终 top-3

### 11.5 `src/evaluate.py`
- route 级评估逻辑可以保留。
- 但评估前必须先把结构化元素对象序列恢复成 `canonical formula`，再和真值 route 做比较。

## 12. 解码与候选筛选
- `v2.0.1` 仍采用“先生成，再做合法性筛选”的基本思路。
- 候选 route 需同时满足：
  - route 语法合法
  - 所有化学式块都能被成功组装为合法的 `canonical formula`
  - 所有元素对象块内部 `GROUP / PERIOD / Z` 一致
  - 元素覆盖约束成立
  - raw / adtv 数量约束成立
- route 去重规则保持：
  - 方法相同
  - raw 集合相同
  - adtv 集合相同
  - 则视为同一路线

## 13. 关于合法候选库
- 当前 `v2.0.0` 已有：
  - `lib/rawLib/legal_raw_reactants.json`
  - `lib/rawLib/legal_additives.json`
- `v2.0.1` 先保留这两类资产，并在新版 preprocess 完成后于本目录内重建。
- 本版暂定策略：
  - 预测序列先恢复出可解析的 `canonical formula`
  - 再按物理约束过滤
- 是否进一步要求“生成出的 raw / adtv 必须出现在合法候选库中”，本版先不强制死锁，保留为后续可切换策略。

## 14. v2.0.1 的非目标
- 不在本版引入连续 Magpie 特征。
- 不在本版引入元素属性连续向量回归。
- 不在本版引入 soft-distance loss。
- 不在本版引入不完整样本联合训练。
- 不在本版改变方法 / 温度 / 时长字段的现有离散化逻辑。

## 15. 实施顺序
- 第一步：把 `v2.0.1` 的 preprocess 改成独立重建版本。
- 第二步：补 `element_table.json`、`stoich_vocab.json`、`formula_object_schema.json`。
- 第三步：把输入化学式和输出 reactant 全部切成结构化元素对象 token 序列。
- 第四步：升级 `predict.py` 的组装与合法性校验。
- 第五步：重训并重新评估 `v2.0.1`。

## 16. 当前目录说明
- 当前这次修改只完成了两件事：
  - 从 `v2.0.0` 初始化独立的 `v2.0.1` 目录
  - 明确 `v2.0.1` 的升级设计说明
- 结构化元素 token 的脚本实现、资产重建、训练与评估，属于下一步工作。
