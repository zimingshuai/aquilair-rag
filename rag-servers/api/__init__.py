"""内部管理接口包（api/admin.py）。

主要 Input：管理后台/运维脚本的 FastAPI 路由请求。
主要 Output：知识库/文档运维接口响应（§8.2/§8.3 统一信封）。

检索对外能力由根目录 ``mcp_server.py`` 的 MCP 门面提供，经 MCP 协议
供任意智能体接入（2026-08-27 撤除 Dify 外部知识库 /retrieval 协议层）。
"""
