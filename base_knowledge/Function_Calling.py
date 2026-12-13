"""通过 OpenAI SDK 调用 Deepseek，实现对话"""
import os
import json
from openai import OpenAI

# 客户端
client = OpenAI(
    api_key=os.getenv("deepseek"),  # Deepseek 的 apikey 已经保存到了系统变量，从中获取
    base_url="https://api.deepseek.com"
)

"""
创建对话: system系统角色：约束 LLM 的聊天范围，前置条件
         user人类角色：由人类发出的话
         assistant AI角色：LLM 返回的话
         tool工具角色：工具的调用结果
"""
completion = client.chat.completions.create(
    # 指定模型名称
    model="deepseek-flash",
    # 构建对话信息列表
    messages=[
        {'role':'system','content':'你是一个足球领域的专家，请针对问题给出简洁正确的回答'},
        {'role':'user','content':'C罗是哪个国家的足球运动员？'},
        {'role':'assistant','content':'C罗是葡萄牙的足球运动员'},
        {'role':'user','content':'内马尔呢？'},
    ]
)

# reasoning_content 字段打印思考过程
print('================思考过程================')
print(completion.choices[0].message.reasoning_content)

print('\n\n')

# content 字段打印模型响应
print('================最终答案================')
print(completion.choices[0].message.content)



"""
============= Function Calling：LLM 调用工具函数 =============
工具描述是 Prompt 的一部分，LLM 会根据工具描述来决定是否调用工具函数
LLM 只能选择使用哪个工具，真正调用工具的是开发者自己实现的函数，是人类！
LLM 确定使用某个工具后，会执行工具函数调用的代码，传入参数，获取结果，然后将结果返回给 LLM，LLM 再根据工具调用的结果生成最终的回答
"""
# 工具定义
tools = [
    {
        "type": "function",   # 工具类型，function 表示函数调用
        "function":{       # 工具定义，包括名称、描述、参数等
            "name":"get_closing_price",   # 工具名称
            "description":"使用该工具获取股票的收盘价",  # 工具描述
            "parameters":{    # 工具参数定义
                "type":"object",
                "properties":{
                    "name":{   # name 参数相关信息
                        "type":"string",
                        "description":"股票名称",
                    }
            },
                "required":["name"]
            },
        }
    },
]



"""包含工具调用的对话补全"""
def chat_messages(messages):
    """带工具调用的对话"""
    response = client.chat.completions.create(
        model="deepseek-flash",  # 指定模型名称
        messages=messages,  # 对话信息列表
        tools=tools,  # 可用工具列表
        tool_choice="auto"  # 工具调用模式，auto 表示 agent 自己选择是否调用工具
    )
    return response

def get_closing_price(name):
    """工具功能的具体实现：获取股票收盘价"""
    if name == "青岛啤酒":
        return "青岛啤酒的收盘价是 50.25 元"
    elif name == "贵州茅台":
        return "贵州茅台的收盘价是 2021.34 元"
    else:
        return f"{name} 的收盘价暂时无法查询"

if __name__=="__main__":
    # 构建对话信息列表
    messages = [
        {'role':'system','content':'你是一个股票领域的专家，请针对问题给出简洁正确的回答'},
        {'role': 'user', 'content': '青岛啤酒的收盘价？'},   # 用于验证单轮对话
        # {'role':'user','content':'青岛啤酒和贵州茅台的收盘价哪个更高？'},    # 用于验证多轮对话
    ]
    res = chat_messages(messages)
    print("==================Agent 回复：==================")
    print(res.choices[0].message.content)
    print("==================调用的工具：==================")
    print(res.choices[0].message.tool_calls)   # 返回的是一个列表，里面包含了所有工具调用的结果
    print("工具名称：", res.choices[0].message.tool_calls[0].function.name)  # 返回调用的工具名称
    """
    更保险的方法，避免 tool_calls 为空
    tool_calls = res.choices[0].message.tool_calls  
    for tc in tool_calls:
        tool_name = tc.function.name
        print(f"工具名称：{tool_name}")
    """
    messages.append(res.choices[0].message)  # 将 Agent 第一轮的回复加入对话信息列表，构建完整的历史对话
    tool_call = res.choices[0].message.tool_calls[0]   # 取出工具调用的结果
    arguments_dict = json.loads(tool_call.function.arguments)  # 将工具调用的参数字符串"青岛啤酒"转换为字典
    price = get_closing_price(arguments_dict["name"])  # 传递参数“青岛啤酒”，调用工具函数获取收盘价
    # 构建对话信息中的 tool 角色，将工具调用的结果加入对话信息列表
    messages.append({'role':'tool','content':price,'tool_call_id':tool_call.id})
    res_ai = chat_messages(messages)  # 将工具调用的结果加入对话信息列表，继续对话
    print("Agent 回复：")
    print(res_ai.choices[0].message.content)  # 打印 Agent 第二轮的回复

    # """==========也可实现多轮对话=========="""
    # if res.choices[0].message.tool_calls != None:   # 判断是否有工具调用，并且在持续调用工具中
    #     messages.append(res.choices[0].message)   # 添加到对话信息上下文
    #
    #     for tool_call in res.choices[0].message.tool_calls:  # 遍历工具调用列表
    #         if tool_call.function.name == "get_closing_price":
    #             arguments_dict = json.loads(tool_call.function.arguments)
    #             price = get_closing_price(arguments_dict["name"])
    #             messages.append(
    #                 {
    #                     'role':'tool',
    #                     'content':price,
    #                     'tool_call_id':tool_call.id
    #                 }
    #             )
    # res_ai2 = chat_messages(messages)
    # print("Agent 回复：")
    # print(res_ai2.choices[0].message.content)
    # print("工具选择：", res_ai2.choices[0].message.tool_calls)  # 打印工具调用结果
