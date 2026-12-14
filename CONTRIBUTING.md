# 开发说明

修改前阅读 AGENTS.md、docs/architecture.md 和 docs/app.md。项目保留 GPL-3.0-or-later 许可证和第三方声明。

安装、启动与测试命令见 README.md。所有工具行为经过 Sentinel；测试仅使用 MockLLM；密钥和运行数据不提交源码。

网页构建输出必须与 TypeScript 源码同步。新增行为先跑通任务、审批、拒绝与停止链路，再增加功能。不恢复已移除的桌面、账号或中继接口。
