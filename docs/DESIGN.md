# 设计文档：可插拔视觉 Grounding 模块

> 数据截至 2026-12-06。本文严格区分「已查证事实」「设计推论」「未能核实」三类结论。
> 本交付未做编译/运行验证，按约定由接入方自行验证。

## 1. 问题与边界

纯 API 调用无法覆盖没有开放接口的应用，Agent 需要「看屏幕」。把每一步截图都送给多模态大模型，是通用但最贵的方案。本模块的定位是**无模型、无平台绑定的纯感知 + 定位层**：

- 对上只暴露 `ground → act → verify` 三个动词与统一错误码；
- 执行器与上层 Agent 只依赖稳定契约，循环住在 Agent 里（对齐 agent-desktop「no model inside」）；
- 通道通过插件供给证据，策略决定路由，验证器负责闭环。

## 2. 调研结论与证据属性

| 结论 | 属性 | 依据 |
|---|---|---|
| 「gothos」同名项目及「约 80% 动作免 LLM」数字 | **未能核实** | 多轮中英文检索无同名仓库/论文/博客，无一手出处；不为其编造来源 |
| Ghost OS：AX 树（50–500ms）→ CDP/DOM → 本地 ShowUI-2B；避免每动作一次视觉推理 | 已查证事实 | [1] |
| Ghost OS 视觉置信度 < 0.5 丢弃；第 2/3 级只在「完全找不到」时触发；第 4 级只在「找到但原生按压失败」时触发 | 二手解读（方向一致，阈值以上游源码为准） | [7] |
| Roubao（肉包）GUI 模式「截图 → 分析 → 操作 → 再截图」，Shizuku + ActionReflector 复检、支付页中止 | 已查证事实 | [2] |
| Roubao 并未公开 a11y/OCR 分层路由，只印证复检闭环 | 已查证事实 | [2] |
| Tactile：observe–ground–act–verify；候选带 source/state/geometry/affordance/provenance；Codex Success@100 41.1%→50.0%；Full-AX 增益约 10 分、Limited-AX 约 5.55 分 | 已查证事实 | [3] |
| agent-desktop：snapshot + ref + 再 snapshot；STALE_REF / AMBIGUOUS_TARGET；仅 error.disposition.retry=safe 才重试 | 已查证事实 | [4][14] |
| Agent-S：按动作类型路由；OCR 词表 + 小模型选 ID；1000×1000 归一化坐标回缩放 | 已查证事实 | [8] |
| SoM 把坐标回归变成编号分类；OCR 外挂 + 坐标对齐；a11y 树需过滤/截断 | 已查证事实 | [4][6][10][15] |
| a11y-first、OCR-fallback、模型兜底；ID 优先、坐标最后 | 已查证事实（多方独立收敛） | [3][10][13] |
| 默认五级回退链、阈值默认值、遥测口径、自适应路由 | **设计推论** | 基于上述事实推导 |
| 原生桌面负载 llm_free_rate 70–90%、画布类 30–50% | **设计推论（待实测）** | 延迟量级差与 Tactile 分组增益推断 |

因此「约 80% 的动作不需要调用 LLM」在本模块中是**可配置的验收目标** `target_llm_free_rate = 0.80`，只能通过固定任务集回归实测，不写进产品宣称。

## 3. 架构分层

```
上层 Agent / 规划器
   │  ground(query) / verify(result) / execute(result, action)
┌──▼──────────────────────────────────────────────────────────┐
│ GroundingLoop        observe → ground → act → verify → 决策 │
│ CascadingGrounding  级联短路、预算、置信度门限、升级原因     │
│ CascadePolicy       动作类型路由、四级配置、自适应画像       │
├──────────────────────────────────────────────────────────────┤
│ Channel 插件层   a11y | dom | ocr | som | coordinate(+cloud) │
├──────────────────────────────────────────────────────────────┤
│ Adapter 层   PlatformAdapter | OcrBackend | LLMClient        │
│              UIA / AX / AT-SPI2 / uiautomator / CDP          │
│              Tesseract / PaddleOCR / EasyOCR                  │
│              本地 sidecar / OpenAI 兼容端点 / 注入式           │
└──────────────────────────────────────────────────────────────┘
   │
系统无障碍 API / 截图与输入 / 模型服务
```

辅助组件：`ChannelRegistry`（插件注册与 entry points 发现）、`SnapshotStore`（ref 绑定与 STALE_REF）、`LayoutCache`（只缓存候选集）、`Telemetry`（四维指标面板）、`utils`（角色归一、文本匹配、坐标解析、脱敏）。

## 4. 数据模型契约

- `GroundingQuery`：instruction、action_type、role_hint、text_hint、region、screen_id/size、snapshot_policy、allow_llm/allow_cloud、预算、app_id/platform。
- `GroundingResult`：status（FOUND / AMBIGUOUS / NOT_FOUND / ERROR / NO_GROUNDING_NEEDED）、kind（ELEMENT_REF / BBOX / POINT）、ref + snapshot_id、bbox/point、confidence、source_channel、channel_version、alternatives、affordances、state、verify_spec、llm_calls、latency_ms、trace_id、channel_trace、error。
- `GroundingError`：code（NO_CANDIDATE / AMBIGUOUS_TARGET / STALE_REF / LOW_CONFIDENCE / CHANNEL_UNAVAILABLE / VERIFY_FAILED / TIMEOUT / BUDGET_EXHAUSTED / DEPENDENCY_MISSING / INVALID_OUTPUT）、`disposition.retry`（safe / unsafe / unknown）、suggestion。
- `Candidate`：带 source_channel、state、affordance、provenance，支持回放与失败归因；跨源合并只在「支持同一目标假设」时发生（标签高度相似且框重合/相邻）。
- `CoordinateSpace`：origin、scale_factor、dpi_aware、display_id、safe_area、screen_size、window_origin；所有坐标先归一到统一 screen-point 契约，VLM 的 0..1000 输出统一缩放回屏幕。

## 5. 级联决策

### 5.1 默认回退链

L0 热键/返回/等待直执 → L1 a11y（含 native action）→ L1' dom/CDP → L2 ocr（规则消歧，必要时小模型选 ID）→ L3 SoM/选号 → L4 端到端坐标（本地优先，`coordinate_cloud` 需显式加入链且 allow_cloud=True）→ L5 返回 NOT_FOUND/AMBIGUOUS + 建议。

### 5.2 升级触发条件（四类，分开处理）

| 类型 | 处理 |
|---|---|
| ① 未找到 no_candidate | 升级下一通道 |
| ② 歧义 ambiguous（top1−top2 < margin） | 升级；链用尽返回 AMBIGUOUS + alternatives |
| ③ 不可用 disabled / offscreen / occluded / 通道 unavailable | 升级；缺依赖/权限/超时只记 `channel_unavailable`，不让整链崩掉 |
| ④ 执行后验证失败 verify_failed | **单独处理**：由 `GroundingLoop` 重新 observe 再 ground，不原样重放同一次点击 |

### 5.3 置信度

各通道内部归一到 0..1，**只做门限、不做跨通道 softmax**（a11y 精确匹配、OCR 识别分×相似度、VLM 自报分数互不可比）。命中且 ≥ 阈值即短路；低于阈值留作 best_effort（默认关闭，即「不瞎点」）。

### 5.4 阈值与预算（全局默认，支持平台/应用/query 四级覆盖）

| 配置 | 默认 | 说明 |
|---|---|---|
| a11y_min_score | 0.75 | 精确 1.0 / 包含 0.8 / 模糊 0.6（被拒） |
| ocr_min_recognition / ocr_min_text_similarity | 0.60 / 0.80 | 双门限 |
| ocr_min_score | 0.80 | 候选综合分 |
| som / vision_min_confidence | 0.50 | 与 Ghost OS 一致 |
| ambiguity_margin | 0.10 | 分差过小判歧义 |
| timeouts_ms | a11y 500 / dom 800 / ocr 1500 / som 4000 / coordinate 5000 | 单通道超时 |
| max_escalations / max_llm_calls_per_action | 4 / 1 | 升级与模型调用预算 |
| allow_llm / allow_cloud | True / False | 离线与合规可一键裁剪 |

影子模式 `shadow_mode=True` 记录「若换通道会怎样」用于离线调参；`adaptive_routing` 按应用画像（≥20 样本）把长期高命中的 a11y 提权、低命中的降权，决策写入 trace 可解释、可回滚。预置画像：`chrome` 把 dom 提前、`canvas` 直接跳到 som/coordinate、`ios` 以 OCR/视觉为主。

## 6. 可插拔机制

- `register_channel("name", capabilities=...)` 装饰器 / `ChannelRegistry.register()` 显式注册 / `load_entry_points("grounding_kit.channels")` 动态发现；
- 插件声明 `ChannelCapabilities`（platforms、actions、cost_tier、needs_llm、needs_network、supports_ref…），策略据此在 `allow_llm=false`、离线、无云授权时自动裁剪链；
- 可选依赖按通道切分（extras），缺依赖 → `available()` 返回 False → 级联跳过；
- 重模型走独立 sidecar（`LocalSidecarClient`），主进程只持 HTTP 客户端与超时熔断；适配器不共享全局状态；
- 模型输出统一 schema 校验：非数字、越界、多余文本一律 `INVALID_OUTPUT`，不崩溃、不瞎点。

## 7. 闭环与验证

`GroundingLoop.step()`：ground → 敏感动作确认（支付/删除/发送）→ execute（affordances 优先原生语义动作）→ **fresh 观察** → verify。

验证三类证据：语义差分（a11y 快照的值/选中态/结构哈希）、文本差分（OCR/节点文本）、视觉差分（截图布局哈希）。判定：

- `CONFIRMED`：状态按预期改变；
- `UNVERIFIED`：验证线索为空或三类证据都弱（如实记录，不判成功）；
- `CHANGED_UNEXPECTEDLY`：出现新对话框/错误文案 → 交规划层重规划；
- `STALE_REF`：界面已变化，强制重新 snapshot。

错误对象带 `disposition.retry`，只有 `safe` 才自动重试；金额输入、支付等副作用动作默认不自动重放。

## 8. 遥测口径与 80% 校准

- `llm_free_rate_grounding`（**主口径**）＝ 需 grounding 动作中 `llm_calls=0` 的占比；
- `llm_free_rate_all_actions`（辅口径）含热键/wait，会虚高，仅作对照；
- 其余：channel_hit_rate、escalation_reasons 分布、verify_pass_rate / unverified_rate、p50/p95 延迟（按通道）、tokens、cost_per_action、stale_ref_rate、retry_rate、channel_unavailable_rate。
- 验收必须**联合看** `llm_free_rate` 与 `verify_pass_rate`：只升免 LLM 率而掉复检通过率是假优化。

建议三层评测：单步 grounding 集（a11y 完备 / AXGroup / 纯画布 / 图标-only / 多同名按钮 / DPI 缩放 / 滚动中七类）、端到端任务集、故障注入集（树陈旧、权限撤销、模型超时、坐标越界）。每次阈值或适配器变更跑同一任务集回归。

## 9. 隐私与安全

- 遥测事件经 `sanitize()` 脱敏：不记录元素文本、指令原文、截图，应用标识只存短哈希；
- `allow_llm=false` 提供纯确定性模式，数据不出端；
- 截图、snapshot、剪贴板可能含隐私，日志分级、不写公共日志；
- 模型插件不得访问执行器与剪贴板，只拿脱敏后的候选文本与活动区域裁剪图；
- 敏感动作执行前强制人工确认（与 Roubao 支付页自动中止同思路）。

## 10. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 树质量因应用/系统升级突变 | completeness 先验 + channel_hit_rate 告警 + 自动降权 |
| HiDPI / 多屏 / 窗口未全屏导致坐标漂移 | 统一 CoordinateSpace、窗口绑定 ref、禁用跨屏缓存 |
| 视觉通道「看似成功」 | 强制 verify，弱证据判 UNVERIFIED |
| LLM-free 率被热键虚高 | 分母分两种口径 |
| 插件依赖膨胀 / 供应链 | 可选依赖隔离、版本与哈希写入 trace |
| 树漏掉灰掉按钮等视觉状态 | 树 + 截图旁证 + 点击后校验三者组合 |

## 11. 分阶段落地

1. **无模型**：PlatformAdapter + A11yChannel + ref/STALE_REF + 树差分验证 + 热键直执；目标 llm_free_rate > 90%、verify_pass_rate > 95%。
2. **加 OCR**：规则消歧、跨源合并、锚点策略；目标 NOT_FOUND 显著下降且免 LLM 率不明显下滑。
3. **加模型兜底**：SoM + CoordinateChannel（本地优先），开启自适应与影子调参；目标全任务集达到设定目标（如 70–80%）且 verify 不降。
4. **工程化**：MCP server 形态、插件市场式注册、遥测面板、故障注入回归、权限引导。

## 12. 当前实现的边界（诚实清单）

- 各平台 Adapter 已给出 UIA / AX / AT-SPI2 / uiautomator / CDP 的遍历与归一化骨架；**原生动作（InvokePattern / AXPress / performAction）需接入方把 ref 绑定到平台原生元素句柄**（`native_action` 内已标注替换点）。iOS 未提供稳定 a11y 适配器，默认走 OCR/视觉。
- 未包含 MCP server 外壳（可把 `ground/verify` 包成工具，契约已就绪）。
- 云端坐标通道 `coordinate_cloud` 需显式加入 `channel_order` 且 `allow_cloud=True`。
- **本交付未编译、未运行验证**；接入方请执行 `python -m compileall grounding_kit` 与 `python examples/quickstart.py`。

## 引用来源

1. Ghost OS 官网：https://ghostwright.dev/ghost-os
2. 肉包 Roubao 解析（腾讯云开发者社区）：https://cloud.tencent.com/developer/article/2607447
3. Tactile（arXiv 2607.14443）：https://arxiv.org/html/2607.14443v1
4. vercel-labs/agent-desktop：https://github.com/vercel-labs/agent-desktop
5. OmniParser-v2.0 模型卡：https://huggingface.co/microsoft/OmniParser-v2.0
6. UI-TARS / ScreenSpot-Pro 榜单：https://microsoft.github.io/FIVE-UI-Evol
7. Ghost OS 感知层拆解（GitCode 博客）：https://blog.gitcode.com/2fbab06497b1d69506658f31a6617b82.html
8. Agent-S OSWorldACI 文本 grounding：https://deepwiki.com/SimularAI/Agent-S/4.3-visual-and-text-grounding
9. ScreenSpot-Pro 背景：https://baike.baidu.com/item/ScreenSpot-Pro/68693388
10. GUI grounding 术语与两阶段管线：https://ossaihub.com/glossary/gui-grounding
11. GUI Agent 工程化（CDP / SoM / 树裁剪）：http://www.d7kj.com/blog/2026/08/29/computer-use-agent-engineering
12. 基于 MLLM 的 GUI Agent 第八章（SoM 与 OCR 对齐）：https://zsc.github.io/dialogue_home_gui_agent/chapter8.html
13. Terminator：一个 click 工具、七条 grounding 路径：https://t8r.tech/t/accessibility-api-computer-use-agents
14. agent-desktop 深度解析（ref / STALE_REF）：https://www.echovic.com/blog/ai/agent-desktop-deep-dive
15. Accessibility-Tree Grounding for Interface Navigation：https://scixa.com/article?slug=accessibility-tree-grounding
16. 无障碍树 token 成本与 OSWorld 消融实测：https://mp.weixin.qq.com/s?src=11&timestamp=1796540847&ver=7131
17. TREX / 无障碍树与截图消融：https://www.openai-hub.com/news/2972/
