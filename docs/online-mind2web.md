# Online-Mind2Web 本机评测

评测入口是 `scripts/online_mind2web.py`，执行的是项目现有 MuseAgent，而非重写的浏览器
Agent。主循环、电脑操作器、Qwen 模型和 Sentinel 均复用原实现。评测只向 Agent 提供
`computer_screen`、`computer_act`、`computer_task`、`terminate` 和 `ask_user`。

## 数据与官方评分器

数据来自 [osunlp/Online-Mind2Web](https://huggingface.co/datasets/osunlp/Online-Mind2Web)，
当前任务文件需要 Hugging Face 登录并取得访问权限。不要将访问令牌写进源码或命令行。
下载官方 `Online_Mind2Web.json` 保存为 `data/benchmarks/online-mind2web/tasks.json`，并记录
Hugging Face 数据仓库的具体版本标识。该标识用于说明数据版本，不计算额外的哈希校验。

复用 [官方评分代码](https://github.com/OSU-NLP-Group/Online-Mind2Web)：将其 `src/utils.py`、
`src/methods/webjudge_online_mind2web.py` 及根目录 `LICENSE` 保存在
`data/benchmarks/online-mind2web/official/` 下的原始相对位置。也可以在该目录使用完整官方
仓库。评分代码必须来自可信的官方版本，不修改其任务要点提取、截图筛选或最终判断算法。

数据许可为 CC BY 4.0，官方代码为 MIT；使用时保留来源、许可证并引用 Online-Mind2Web
及原始 Mind2Web 论文。数据、截图、运行记录及浏览器资料均位于原有忽略的 `data/` 下。

## 首次运行

需要已配置 Qwen 密钥的 nanoMuse、Google Chrome 和可用的 Windows 图形会话。
先停止 nanoMuse 局域网服务；同一台电脑不能同时由日程、聊天和评测争抢鼠标键盘。
任务执行期间不要操作电脑；将鼠标移到屏幕角落可触发现有 PyAutoGUI 紧急停止。

```powershell
# 安装唯一新增的评分依赖 backoff，其他能力使用项目已有依赖。
.\.venv\Scripts\python.exe -m pip install -e ".[hands,evaluation]"

# 从项目根目录启动。将版本占位文字替换为下载任务文件时记录的真实仓库版本。
# 输出目录必须为新目录；脚本拒绝覆盖旧评测，不会自动续跑或迁移旧格式。
.\.venv\Scripts\python.exe scripts/online_mind2web.py `
  --tasks data/benchmarks/online-mind2web/tasks.json `
  --revision <任务数据仓库版本> `
  --webjudge-source data/benchmarks/online-mind2web/official/src `
  --output data/benchmarks/online-mind2web/runs/pilot-01 `
  --count 5 --seed 42 --max-actions 30 --timeout 600
```

默认在排序后的官方任务列表上以 seed=42 无放回抽取 5 个任务，不根据运行结果换题。
每个任务从数据指定网站启动，保留官方 `reference_length`，不将其替换成 Agent 步数。
`max-actions` 计数的是实际下发的电脑动作调用，跨电脑子任务累加；`timeout` 为单任务
执行时间上限，单位为秒。模型预检失败时整批停止，不把尚未执行的任务记为失败。

后续全量评测使用 `--count 300` 和新的输出目录，并保留相同的模型、预算和任务快照。
网站会变化，评测日期、数据版本、网络条件、模型与评分模型均应同时记录。

## 输出与评分含义

- `manifest.json`：抽样任务、数据版本、模型及执行预算。
- `preflight.json`：模型接口是否就绪；预检只调用模型，不操作桌面。
- `<task_id>/result.json` 和 `trajectory/`：v2 字段结构，每步明确绑定动作与真实截图。
- `<task_id>/actions.json`：实时落盘的动作证据；`execution.json` 为执行状态与耗时。
- `<task_id>/evaluation.json`：官方 WebJudge 算法的要点、截图判断、最终结论和评分模型。
- `<task_id>/runtime/`：原有 Agent Trace、隔离工作区及测试浏览器资料。
- `summary.json`、`report.json`：逐任务结果及整批成功率。评分异常保持 `success=null`；
  只有全部计划任务执行且评分完毕，才产生完整成功率。

`TASK_COMPLETE` 只是轨迹终止标识，不表示任务成功。最终回答单独保存，不能作为动作
输入官方评分器。`action_status=SUCCESS` 表示原有操作器报告该次调用未出错，不代表
任务完成。原生拖拽、双击及其他鼠标按钮以准确的动作词记录，供本地 WebJudge 阅读；
若提交官方排行榜，需先确认其动作词验证器是否接受这些扩展。

桌面后端无法提供可信 URL 时不编造逐步 URL。每个普通动作的图片来自执行前一帧，
终止步骤使用最终桌面截图；不以另一帧补齐缺失图片。内部思考字段显式为 null。

评分使用官方三阶段算法和阈值 3，接口替换为项目当前 Qwen 模型。该结果是
**WebJudge（Qwen）本地评测**，不能直接与官方历史 o4-mini 结果比较。小样本 5 题仅用于
验证执行、证据和评分链路，不代表全部 300 题的能力。登录、验证码、敏感审批等阻碍应
保留在运行证据中，不能自动接管真人步骤或选择性剔除失败任务。

## 检查

```powershell
# 新增测试均模拟模型与电脑，不调用真实 API，不移动鼠标。
.\.venv\Scripts\python.exe -m pytest -q tests/test_online_mind2web.py
```
