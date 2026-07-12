实验人员视角下的整体流程示意（v1）

```text
           实验人员输入
         （目标晶体化学式）
                    │
                    ▼
         公式解析 + Magpie 特征
      （pymatgen + matminer, 132 维）
                    │
                    ▼
      多头神经网络（method / strategy /
      additive or transport agent / thermal /
              raw selection head）
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
   CLI 脚本 predict.py      Web 平台
  （终端文字说明）     （浏览器右侧配方示意：
                      方法 + 助熔剂/传输剂 +
                      原料比例 + 温度/时间）
```


Project structure (v1):

crystal_ai/
├── data/                  # 原始 / dummy 数据 (JSONL)
├── features/              # 预处理后的特征缓存 (.pkl)
├── models/                # 训练好的模型权重 (.pth)
├── src/
│   ├── preprocess.py      # 数据清洗 + Magpie 特征 + 多头标签生成
│   ├── dataset.py         # PyTorch Dataset + raw selection head 采样逻辑
│   ├── network.py         # 多头网络：method / strategy / additive / thermal / raw
│   ├── train.py           # 最小训练脚本（从 features 训练到 models）
│   └── library.py         # 从 JSONL 构建 raw / flux / transport 全局库
├── predict.py             # CLI：输入 formula，输出完整文字版生长方案
└── web/
    ├── backend/app.py     # FastAPI 接口：/predict，返回 JSON 结构化结果
    └── frontend/          # 纯静态前端 (HTML/CSS/JS)，调用 /predict 并渲染


AI 模型目标（v1，dummy 数据演示）

- **输入 X**：单晶化学式 `formula`  
  - 通过 matminer 生成 132 维 Magpie 组成指纹

- **输出 Y（多头）**：
  - **生长方法（分类）**：flux / CVT (`method_label`)
  - **原料选择策略（分类）**：S1–S6（elemental / halide‑rich / pre‑reacted / oxide / metallic flux / precursor，`strategy_label`）
  - **主添加剂 / 传输剂 + 相对用量（分类 + 回归）**：
    - 从 `type ∈ {adtv, raw_adtv}` 的 reactants 中选出摩尔数 r 最大者作为主 additive / transport agent
    - 标准化化学式 → `additive_main` → 映射为 `additive_label`
    - 回归 `additive_ratio ≈ n(additive) / n(target)`（基于原料投料量和配平近似）
  - **热条件（回归）**：统一预测 `T_high`, `T_low`, `Duration`，在展示层按方法改名为
    - flux：start / end temperature + duration
    - CVT：source / growth zone temperature + duration
  - **原料选择头（raw selection head，多标签 + 打分）**：
    - 从全局 `raw_table.json` 中按元素交集构造候选子库
    - 网络输出对每个候选原料的打分 `raw_logits`，前端显示 top 候选及基于 stoichiometry 的硬编码推荐摩尔比

说明：当前模型在 dummy 数据上训练，仅用于 **验证端到端流程（预处理 → 训练 → CLI 预测 → Web 展示）是否闭环可用**，不用于真实实验指导。