# RoleMemOS · 面向 AI 狼人杀的长程记忆与多智能体运行系统

> 2026 OS 实验课 期末大作业 · 方向 AgentOS / AIOS · 队名「天黑请开机」
> 以标准九人局狼人杀为实验场景，实现一个可运行、可观测、可评测的 Agent 运行内核。

RoleMemOS 让 9 个 LLM Agent 分别扮演玩家独立完成发言、推理、投票与夜间技能。
对局中产生的公开声明、阵营私聊、私有查验与连续状态变化，为 AgentOS 的
**运行（Runtime）、调度（Scheduler）、记忆/上下文（ContextManager）、通信（Message Bus）、
状态（State Store）与权限（Tool Gateway）** 提供可复现的真实任务负载。

---

## 界面预览

| 开局大厅（三档模式 + 运行历史） | 上帝视角对局回放 |
|---|---|
| ![大厅](docs/screenshots/ui_lobby.png) | ![对局](docs/screenshots/shot_day.png) |

| 内核抽屉（调度 / 上下文换页 / 网关） | 历史复盘内核状态重建 |
|---|---|
| ![内核](docs/screenshots/ui_omniscient.png) | ![复盘](docs/screenshots/ui_kernel_replay.png) |

---

## 1. 九人局规则（标准，屠边）

- **配置**：3 狼人 + 3 平民 + 预言家 + 女巫 + 猎人（共 9 人，另设上帝/规则引擎不参与阵营）。
- **夜间顺序**：狼人共同刀人 → 预言家查验 → 女巫用药（解药/毒药每夜最多一瓶）。
- **女巫**：解药救回当晚被刀者；毒药毒杀任意玩家；解药用完后不再获知当晚死讯；首夜可自救（配置项）。
- **猎人**：被狼刀或被投票放逐时可开枪带走一人（可不救/不开枪）；**被女巫毒杀不能开枪**。
- **白天**：公布死讯 → 首夜死者/被放逐者遗言 → 依次发言 → 放逐投票（平票 PK 复投，再平票则无人出局）。
- **胜负（屠边）**：狼人杀光全部神职 **或** 全部平民即胜；好人放逐全部狼人即胜；同夜同时满足按“狼刀优先”判狼人胜。
- **警长**（可选，`rules.sheriff_enabled`，默认关）：上警竞选、1.5 票、移交警徽；默认采用标准「无警长局」。

> 规则依据：狼人杀官方标准规则、萌娘百科、知乎/小红书九人局面杀流程（屠边、女巫用药、猎人开枪、首夜遗言等）。

---

## 2. 架构与模块映射（对应 PPT 中 AgentOS 六大能力）

```
规则事件 submit_event ──▶ Scheduler 分发 ──▶ ContextManager 构造授权上下文
   ──▶ LLM 决策 ──▶ Tool Gateway 校验 ──▶ State Store 提交 + Checkpoint ──▶ Message Bus 投递
```

| AgentOS 概念 | 本实现 | 说明 |
|---|---|---|
| Runtime（执行管理） | `runtime.py` | Build Context → LLM Decide → Tool Execute → Update State，含超时重试/纠正/回退/故障恢复 |
| State（状态存储） | `store.py` | SQLite 持久化：真实状态、事件、动作日志、检查点、审计、上下文日志 |
| Memory（长程记忆） | `context.py` | 受保护状态 + 工作上下文 + 持久事件库；相关性/重要度/新近度/Token 成本打分换页 |
| Scheduler（任务调度） | `scheduler.py` | READY/WAITING 队列，按阶段依赖与并发配额分发 |
| 协作通信 | `bus.py` | 公开 / 阵营(wolf) / 个人 频道，私有消息仅投递对应玩家 |
| Tool / Permission | `gateway.py` | 在动作进入规则引擎前强制校验角色、阶段、参数、目标；越权即拒 |
| 规则引擎 | `rules.py` | 九人局权威状态机、结算与屠边胜负判定 |

**内核接口（数据边界）**：规则引擎 `emit→submit_event` 发布阶段事件；Runtime 调
`ContextManager.get_context(agent_id, budget)` 获取**权限过滤、来源标注**的上下文，
再通过 `ToolGateway.execute_action(agent_id, action)` 提交结构化动作；真实状态仅由规则引擎与受控工具更新。

---

## 3. 关键机制

1. **来源感知的事件记忆**：每条事件记录 `event_id / 轮次 / 来源(系统事实·玩家声明·私有观察) / 可见范围 / 原始引用`。
   检索前先做**权限过滤**（他人私有查验不会进入村民上下文）；摘要保留事件引用；玩家声明不覆盖系统真实状态。
2. **Token 预算驱动的上下文换页**：三级管理——受保护状态（身份/技能/阶段/目标/私有信息）、工作上下文（近况）、
   持久事件库（打分换入）。为系统指令与输出预留 Token；记录候选/选入/依据/实际消耗。
3. **统一调度、工具校验、断点恢复**：Scheduler 维护就绪队列；发言/投票/查验均过网关；动作以唯一 `action_id`
   幂等提交，完成记录与状态快照同事务落盘，重启后跳过已提交动作，避免重复结算。
4. **对照基线**：`b0`（仅最近 N 条可见消息）/`b1`（相关性检索基线）/`b2`（RoleMemOS 完整机制），
   共享相同模型、采样、规则与身份提示词，仅在记忆/上下文组织上不同（上下文三类基线均做可见性过滤，差异在于检索与来源标注）。

---

## 4. 目录结构

```
rolememos/
  config.py     配置加载          tokens.py     Token 估算
  events.py     事件模型          roles.py      角色/提示词/分座
  store.py      State Store       bus.py        Message Bus
  context.py    ContextManager    gateway.py    Tool Gateway
  scheduler.py  Scheduler         runtime.py    Runtime
  rules.py      规则引擎          agents.py     LLM Agent/回退
  game.py       昼夜编排          llm.py        DeepSeek 客户端
  experiments.py 对照实验         web.py        监控面板(FastAPI)
  static/index.html 监控前端      cli.py / __main__.py 入口
benchmarks/     批量评测脚本（数据集生成、记忆/权限/调度/恢复/消融/问答/对局评测与汇总）
docs/           课程设计文档、批量评测结果报告、界面截图
examples/       示例对局 JSON 与评测结果 JSON
data/rolememos.db  预置 23 局历史对局，免 API Key 即可打开面板复盘
config.json     配置（api_key 默认留空，可用环境变量覆盖）
README.md       本文件            REPORT.md     自动生成的机制对照实验报告
```

---

## 5. 快速开始

```bash
git clone https://github.com/dhb-1/RoleMemOS.git
cd RoleMemOS
pip install -r requirements.txt   # fastapi uvicorn httpx pydantic jinja2
```

### 5.1 免 API Key 演示（看历史对局，推荐先跑这个）

仓库内 `data/rolememos.db` 已预置 23 局完整对局记录，**不需要联网也不需要 API Key**：

```bash
python -m rolememos serve --port 8000
```

浏览器打开 http://127.0.0.1:8000 → 在「大厅」右栏点击任意历史对局，即可上帝视角逐条回放
发言/查验/用药/投票，并开关右侧「内核抽屉」查看调度队列、上下文换页、网关裁决的逐帧重建。

### 5.2 配置 API Key（跑新对局 / 评测时需要）

两种方式任选其一：

```bash
export DEEPSEEK_API_KEY=sk-xxxx        # 方式一：环境变量
```

或在 `config.json` 的 `api.api_key` 字段中填入你的 Key（仓库内默认留空）。
默认使用 DeepSeek OpenAI 兼容接口，可用环境变量 `DEEPSEEK_BASE_URL / DEEPSEEK_MODEL` 覆盖。

### 5.3 完整功能

```bash
# 1) 无网络逻辑自检（角色/可见性/网关/胜负/上下文，不需要 API Key）
python -m rolememos selftest

# 2) 跑一局完整 LLM 对局（默认 B2）
python -m rolememos play --mode b2 --seed 20261208

# 3) 启动监控面板（进入「大厅」：开启新对局 / 调取运行历史复盘）
python -m rolememos serve --port 8000
#    加 --auto-start --mode b2 可启动后自动开一局
#    浏览器打开 http://127.0.0.1:8000

# 4) 对照实验 + 生成 REPORT.md（--quick 仅跑内核机制实验，不做三局对战）
python -m rolememos eval --quick
python -m rolememos eval
```

配置在 `config.json`：API 端点/模型/温度、并发配额、Token 预算、规则开关、种子等。

---

## 6. 监控界面（演示重点）

界面分为**对局主界面**与**内核抽屉**两层，一键在"玩家视角"与"内核视角"之间切换。

### 6.1 大厅、对局主界面与历史复盘（狼人杀风格）
- **开局大厅**：进入即弹出居中的「大厅」——左栏为**开启新对局**（B2/B1/B0 三档模式卡），右栏为**运行历史**：每局以卡片列出模式、胜负、轮次、公开/总事件数、时间与角色构成，点击任意一条即载入该局的**完整复盘**。
- **历史复盘（回放）**：**默认以上帝视角**播放——狼队刀人、预言家查验、女巫用药等夜间私密事件以紫色虚线气泡逐条写清（"狼队（3号/6号/8号）今晚刀杀 1 号"），并与公开事件按时间线混排；底部播放条支持 ▶/⏸、0.5×/1×/2×/4× 倍速、时间轴拖动跳转与事件计数，「公众视角」开关可隐藏私密事件只看公开信息。
- **座位与头像**：9 名玩家分布在牌桌左右两侧，每位玩家一个**以座位号为头像**的圆形头像（渐变配色），下方显示"N号"与**常驻身份标签**（狼人/预言家/女巫/猎人/平民，无需等到终局），出局者置灰划除；发言者名字同样标注身份。
- **中央舞台**：显示当前天数/夜数、正在发言者的头像、阶段播报（"天黑请闭眼 / 天亮了 / 依次发言 / 投票放逐"）、当前发言的实时引用、存活人数。
- **对话框**：以**居中悬浮、独立成窗**的整块面板叠在牌桌之上（标题栏 + 实时红点 + 边框投影，两侧座位依旧可见）；玩家发言为带头像的气泡、法官系统播报为居中的蓝色条、遗言为红色气泡；**每段发言播放后停留 5 秒**便于阅读，整体按事件流顺序逐条回放。右上角提供**暂停/继续**按钮，暂停后当前台词保留在屏上，方便逐句分析推理线索后恢复播放。
- **投票环节**：每个白天的放逐投票以**投票卡片**呈现——逐条列出"N号 → M号 / N号弃票"的票型、汇总各人票数；平票时进入 PK 复投并再次展示复投票型，随后给出放逐结果（法官蓝色播报）。
- **白天/黑夜主题**：白天为暖色羊皮纸敞亮风格，夜晚切换为深蓝夜空 + 月亮辉光；**主题与天/夜分隔线严格跟随正在回放的轮次与阶段**——每夜先播"🌙 天黑请闭眼"法官播报并进入暗色过场、天亮后播"☀️ 第 N 天"分隔线切回暖色，逐轮交替，与实际局内轮次一致。

### 6.2 内核抽屉（AgentOS 可视化）
抽屉展示的**不是"对局过程"，而是对局进行时 OS 内核的实时运行状态**。对局只是驱动载荷，
真正被观测的是 AgentOS 六大能力在每一步决策中的运作痕迹。前端通过 SSE（`/api/stream`）订阅
`state` / `schedule` / `task` 三类事件，逐帧刷新以下内核面板。**查看历史复盘时，内核抽屉同样会动**：
前端调用 `/api/replay/{gid}/kernel` 读取该局落盘的 `context_log` / `action_log`，按事件时间轴与轮次
重建调度队列、上下文换页、网关裁决与总线计数，并随回放/拖动时间轴逐条推进。

| 面板 | 对应内核能力 | 实时展示内容 |
|---|---|---|
| **Runtime 流水线** | Runtime 核心循环 | 每个任务走 `Build Context → LLM Decide → Tool Execute → Update State` 四阶段，当前阶段高亮动画 |
| **Scheduler 调度队列** | Scheduler（READY/WAITING） | 各状态任务计数（waiting/ready/running/done）、并发配额占用、任务 chip（座位·动作·依赖） |
| **Context 换页** | Memory（三级记忆 + Token 预算） | 预算条（protected / memory / 余量）、逐步 Token 用量、选入事件列表带**来源徽章**（system_fact / player_claim / private_obs）与单条成本 |
| **Tool Gateway** | 工具/权限 | 每次动作的允许/拒绝判定、被拒原因、fallback 标记；对应 `/api/log` 中 `ok/reason/fallback` |
| **Message Bus** | 通信 | public / faction / personal / private 四类通道的投递计数 |
| **State Store / Checkpoint** | 状态存储与恢复 | 事件数、已提交动作数、检查点数、平均/峰值上下文 Token、上下文构建步数 |

同时保留上帝视角的辅助区：座位身份/存活/警长、公共事件流、执行日志（角色/动作/通过与否/Token/延迟）。
可一键分别运行 B2/B1/B0，对比**同一历史下内核换页策略**造成的记忆差异。这让"内核在跑"这件事本身成为
可观测对象——调度、换页、鉴权、提交、检查点都以实时指标的形式显现在同一屏。

---

## 7. 实验与指标口径（详见 REPORT.md）

| 维度 | 设置 | 指标 |
|---|---|---|
| 长程记忆 | 固定可重放事件流；多档 Token 预算 | 授权关键事件召回率、来源标注率、未授权泄露数、Token/步 |
| 权限与可信性 | 越权查验/错误阶段投票/非女巫用药/伪造系统通知/致死目标 | 网关拦截率、非法成功数、合法动作误拦 |
| 运行可靠性 | 动作提交后注入崩溃并恢复 | 恢复成功率、重复结算次数、检查点 |
| 效率与资源 | 多档预算曲线 | 准确率—Token 成本曲线、平均上下文 Token |

指标口径：召回率 = 上下文包含的应召回关键事件数 / 应召回总数；泄露数 = 未授权内容进入上下文次数；
重复结算 = 同一 `action_id` 的成功提交记录核验。

---

## 8. 实现范围与后续扩展

- **已实现**：九人局完整昼夜流程、女巫/预言家/猎人/屠边、并发调度、权限网关、来源感知记忆与预算换页、
  动作幂等与检查点恢复、B0/B1/B2 基线、监控面板、自动化评测与报告。
- **可扩展**：警长全流程（已实现，默认关闭）、更多玩家/职业、多局并发、按 Token 配额调度、事件回放与跨场景复用。

---

## 9. 仓库内容清单

- 可运行内核与狼人杀应用：`rolememos/`
- 运行监控界面：`python -m rolememos serve`（预置历史对局可直接复盘）
- 自动化评测脚本：`benchmarks/`，内核机制对照实验：`python -m rolememos eval` → `REPORT.md`
- 批量评测结果报告：`docs/RoleMemOS_批量评测结果报告.md`（P0–P8 完整结果与复现步骤）
- 课程设计文档：`docs/OS实验课大作业设计文档.pdf`
- 示例产物：`examples/game_g-2dc62b0b5b.json`、`examples/eval_results.json`
- 原始评测数据集与 154MB 原始 CSV 未纳入仓库，按报告复现步骤可重新生成
