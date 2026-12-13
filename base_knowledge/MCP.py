"""
MCP：提供 Agent 与外界交互的统一标准，实现工具的通用化和标准化
分为 MCP Host + MCP Server
MCP Host：发起请求的应用程序，包括 LLM + MCP Client
MCP Client：客户端，向 LLM 提供可选择的工具和资源列表
MCP Server：中间服务器，与 MCP Client 一对一，接收来自 Client 的请求，进行工具调用或资源访问（工具、资源、提示词）
"""

print("==================基于 MCP 的 Text2SQL 数据库查询==================")
