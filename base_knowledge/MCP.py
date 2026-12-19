"""
MCP：提供 Agent 与外界交互的统一标准，实现工具的通用化和标准化
分为 MCP Host + MCP Server
MCP Host：发起请求的应用程序，包括 LLM + MCP Client
MCP Client：客户端，向 LLM 提供可选择的工具和资源列表
MCP Server：中间服务器，与 MCP Client 一对一，接收来自 Client 的请求，进行工具调用或资源访问（工具、资源、提示词）
"""

print("==================基于 MCP 的 PostgreSQL 数据库自然语言查询==================")
"""
MCP Host 采用 Code Buddy
PostgreSQL 数据库采用 docker 部署，端口 5432，初始数据库 postgres，用户名 postgres，密码：xy19980603
           ---新建数据库 mcp_db，新建表 users 和 score，已传入数据
"""
 
