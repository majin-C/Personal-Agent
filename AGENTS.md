# AGENTS.md

本项目是局域网最小版 nanoMuse。用户通过浏览器直接控制电脑上的 Python Agent。

## 范围

保留任务执行、执行记录、审批、拒绝、停止、会话持久化、模型配置、文件下载和本机电脑操作。
后台任务统一通过 reminders 日程登记，由 server/scheduler.py 周期检查并执行；网站、软件、文件等条件监听共用 watch 日程，不增加特定网站的独立功能。
无 Electron、账号、中继或跨设备同步。保留用户明确要求恢复的企业微信长连接，用于通知、任务、审批、追问和停止；不要恢复其他聊天渠道。不要增加兼容层、迁移或中继回退。
原有 Agent、Sentinel、工具与 Vault 继续复用；`phone/` 的公共操作器仍被电脑操作引用。
架构在 `docs/architecture.md`，HTTP/WebSocket 协议在 `docs/app.md`。

## 开发规则

- 修改代码时写清楚目的和边界注释；代码模块化，选择满足需求的最简单实现。
- 先检查已有依赖，优先复用 FastAPI、React、现有工具和权限逻辑。
- 工具操作一律经过 Sentinel；密钥存入 Vault，不返回网页或写入源码。
- 同一电脑一次执行一个任务；停止必须取消等待中的审批和追问。
- 日程通过自然语言和原生工具调用创建，到期执行复用 Agent/Sentinel；监听检查点与通知必须同时持久化，无变化不打扰用户。
- 后台日程、当前轮次停止和长期取消语义分开；解除企业微信绑定要撤销该绑定创建的长期任务。
- 企业微信复用现有任务服务和 Sentinel；必须先由网页确认配对，权限同时绑定发送者和会话。
- Python 类型注解完整，Ruff 行宽 100；测试使用 MockLLM，不调用真实模型。
- 修改前端后重建 `nanomuse/server/static/`，与源码一起提交。
- 修改用户行为时更新文档和 CHANGELOG；不自动升级版本号。

## 检查

```powershell
# Python 检查。
.\.venv\Scripts\python.exe -m ruff check nanomuse tests scripts
.\.venv\Scripts\python.exe -m ruff format --check nanomuse tests scripts
.\.venv\Scripts\python.exe -m mypy
.\.venv\Scripts\python.exe -m pytest -q -m "not live"
# 网页检查与构建。
cd web
npm ci
npm run check
npm run build
```
