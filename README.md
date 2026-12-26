# grounding-kit · 可插拔视觉 Grounding 模块

> **仓库来源**：元宝分享链 https://yb.tencent.com/s/i8xBLyYSERNH （「Agent 视觉感知策略与零 LLM 调用优化」）交付的 `grounding_kit`，
> 落库到 `abyss-tool` 为 `visual-grounding`。原包未做编译 / 运行验证；本仓库新增 22 个单元测试并修复一处复检假阳性（见下），
> 构建验证以 GitHub Actions 为准。这是 **Python 参考实现**；Android 侧由 `a11y-agent-bridge`（a11y 通道）与 `device-tool-registry`（设备能力）承接。


纯 API 调用覆盖不到没有开放接口的应用，Agent 必须「看屏幕」；但每一步都把整屏截图丢给多模态大模型是最贵的做法。本模块把屏幕定位做成**可插拔的感知层**：按当前场景自动选择感知通道，能不进模型就不进模型。

```
L0 热键 / 返回 / 等待      → 无需 grounding，直执
L1 a11y 无障碍树查询       → 零 LLM，精确 role+name，命中即短路
L1' dom / CDP             → 浏览器场景（Chrome 把网页摊平成 AXGroup 时提前）
L2 ocr 文本框定位          → 零 LLM，规则消歧；必要时小模型选 ID
L3 som + 小模型选号        → 把坐标回归变成离散分类
L4 coordinate 端到端 VLM   → 本地 sidecar 优先、云端显式开启
L5 NOT_FOUND / AMBIGUOUS   → 返回错误码与建议，不瞎点
```

## 全面搜索学习的结论（重要）

| 对象 | 查证结果 |
|---|---|
| **gothos** | 多轮中英文检索**未找到同名仓库/论文/博客**；「三级级联、约 80% 动作免 LLM」暂无可追溯的一手出处。本模块把它当作设计范式参考，不把 80% 写成事实 |
| **Ghost OS**（最接近的可查证实现） | macOS AX 树（50–500ms）→ CDP/DOM → 本地 ShowUI-2B 视觉定位；官方明确要避免「每动作一次视觉推理」；视觉结果 confidence < 0.5 直接丢弃 |
| **Roubao 肉包** | GUI 模式确为「截图 → 分析 → 操作 → 再截图」闭环（Shizuku、ActionReflector 复检、支付页自动中止）；**但它是纯视觉闭环，不印证分层省 LLM**，只印证复检闭环的必要性 |
| **Tactile** | observe–ground–act–verify；候选带 source / state / geometry / affordance / provenance；弱验证如实记录；Full-AX 与 Limited-AX 增益差异显著 |
| **agent-desktop** | snapshot + ref + 再 snapshot；`STALE_REF` / `AMBIGUOUS_TARGET`；无内置模型，循环住在 Agent 里 |
| **Agent-S / OSWorldACI** | 按动作类型路由：hotkey/wait/done 不 grounding；OCR 词表 + 小模型选 ID；1000×1000 归一化坐标 |

因此：

- **80% 是待实测的验收目标**，不是承诺数字。模块提供 `llm_free_rate` 遥测，且**分母分两种口径**（需 grounding 动作 / 全动作），避免被热键与空操作虚高。
- 分层收益与应用语义质量强相关：原生桌面负载预计 70–90%，画布/浏览器重绘类可能跌到 30–50%。
- 置信度只做门限（跨通道不可比），最终成败由**执行后复检**决定；弱证据一律 `UNVERIFIED`，绝不假装成功。

主要来源见 [docs/DESIGN.md](docs/DESIGN.md) 末尾的引用列表。

## 安装

核心零第三方依赖（标准库即可运行级联、缓存、遥测、闭环）：

```bash
pip install -e .
# 按需装可选依赖，缺哪个就自动跳过哪个通道
pip install -e '.[ocr-tesseract]'          # 或 ocr-paddle / ocr-easyocr
pip install -e '.[platform-windows]'       # 或 platform-macos / platform-linux
```

## 30 秒上手

```python
from grounding_kit import (
    CascadingGrounding, GroundingConfig, GroundingQuery, ActionType,
    ElementNode, BBox, Screenshot, InMemoryScreenSource,
    StaticNodesAdapter, CallableOcrBackend, OcrBox,
)
from grounding_kit.adapters import CallableLLMClient

nodes = [
    ElementNode(id="1", role="button", name="保存",
                bbox=BBox(100, 200, 80, 32), actions=["native_press"]),
]
adapter = StaticNodesAdapter(nodes)
g = CascadingGrounding.assemble(
    config=GroundingConfig(allow_llm=False),      # 纯确定性模式，数据不出端
    adapter=adapter,
    screen_source=InMemoryScreenSource(Screenshot(width=1280, height=720,
                                                 layout_hash="stable")),
    ocr_backend=CallableOcrBackend(lambda shot, region: [
        OcrBox("提交订单", BBox(500, 400, 90, 28), 0.95, "l1")]),
)
r = g.ground(GroundingQuery("点击保存按钮", screen_size=(1280, 720),
                            text_hint="保存"))
print(r.status, r.source_channel, r.llm_calls)   # FOUND a11y 0
print(g.telemetry_report()["llm_free_rate_grounding"])
```

完整可运行示例见 `examples/quickstart.py`（含 a11y 命中、OCR 兜底、开启模型后的 L3/L4 兜底、遥测输出）；自定义插件见 `examples/custom_channel.py`。

## 执行闭环

```python
from grounding_kit import GroundingLoop, Action, GroundingQuery, ActionType

loop = GroundingLoop(g, confirm_callback=lambda text, res: True)
rec = loop.step(GroundingQuery("保存", ActionType.CLICK,
                               text_hint="保存", screen_size=(1280, 720)),
                action=Action(op="click", trace_id=""))
print(rec.decision, rec.verify_result.outcome)
```

`ground → act → verify` 三步对应 Roubao 的「截图→分析→操作→再截图」，但「分析」被替换成分级路由；验证失败会**重新观察后再 ground**，不原样重放同一次点击。

## 写自己的通道

```python
from grounding_kit import register_channel, PerceptionChannel, ChannelCapabilities
from grounding_kit.types import ObserveResult, Candidate

@register_channel("my_detector", capabilities=ChannelCapabilities(needs_llm=False))
class MyDetector(PerceptionChannel):
    name = "my_detector"
    def observe(self, query, ctx):
        # 无候选时返回空列表，不要抛异常；缺依赖时 available() 返回 (False, 原因)
        return ObserveResult(candidates=[Candidate(id="x", label=query.text_hint, ...)])
```

然后在配置里把名字放进 `channel_order` 即可。第三方插件也可通过 entry point
`grounding_kit.channels` 自动发现（`ChannelRegistry.load_entry_points()`）。

## 遥测口径

```python
report = g.telemetry_report()
report["llm_free_rate_grounding"]   # 主口径：需 grounding 动作中的免 LLM 率
report["llm_free_rate_all_actions"] # 辅口径：全动作（含热键/wait，会虚高）
report["channel_hit_rate"]          # 各通道首命中率
report["escalation_reasons"]        # no_candidate / ambiguous / disabled / verify_failed / timeout
report["verify"]["unverified_rate"] # 弱证据占比，防止「点歪当成功」
```

遥测事件默认脱敏：**不记录元素文本、指令原文、截图**，应用标识只存短哈希。

## 目录

```
grounding_kit/
  types.py / config.py / base.py / registry.py     # 契约、四级配置、插件注册
  cascade.py / policy.py / loop.py                 # 级联核心、路由策略、执行闭环
  telemetry.py / cache.py / utils.py              # 指标面板、ref 快照、工具
  channels/  a11y.py dom.py ocr.py llm.py         # 五个内置通道
  adapters/  platform.py ocr_backend.py llm_client.py  # 可热替换适配器
docs/DESIGN.md            # 设计文档（事实/推论标注、阈值、风险、落地阶段）
examples/                 # 零依赖可运行示例
```

> 本交付未做编译/运行验证，按约定留给你在本地 `python -m compileall` 与跑示例时检查。
