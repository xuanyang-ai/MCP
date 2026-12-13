"""
Agent 设计模式：ReAct、Reflexion、ReWOO

ReAct 模式：
任务+工具描述 → LLM → LLM 通过推理确定解决任务所需的工具 → 人类基于 LLM 的反馈调用工具 →
外部环境给出工具结果，人类将结果反馈给 LLM → LLM 进行观察，判断是继续调用工具还是输出最终结果

Reflexion模式：
提问 → ReAct LLM 回复，并将思考过程、工具调用流程、中间结果和最终回复等轨迹信息存入短期记忆 →
评估 LLM 对轨迹信息进行评估，给出评价 → 自我反思 LLM 根据轨迹信息和评价进行自我反思，将反思后的经验存入长期记忆 → 相似问题得到更优回答

ReWOO模式：
提问 → 计划 LLM 列出解决步骤 → 解决 LLM 根据步骤调用所有需要的工具，一次性解决问题
"""


import os
import json
import re
from openai import OpenAI

"""
ReAct 范式的提示词模板
"""
ReAct_Prompt = """
尽你所能回答以下问题。你可以使用以下工具：

{tools}

请使用以下格式，其中Action字段后必须跟着Action Input字段，并且不要将Action Input替换成Input或者tool等字段，不能出现格式以外的字段名，每个字段在每个轮次只出现一次：

Question: 你需要回答的输入问题 
Thought: 你应该总是思考该做什么 
Action: 要采取的动作，动作只能是[{tool_names}]中的一个 ，一定不要加入其它内容
Action Input: 行动的输入，必须出现在Action后。
Observation: 行动的结果 
...（这个Thought/Action/Action Input/Observation可以重复N次） 
Thought: 我现在知道最终答案 
Final Answer: 对原始输入问题的最终答案

确定了调用的工具后，必须在Action Input中提供调用该工具所需的所有信息。你可以使用多轮对话来调用多个工具。你必须在每个轮次中提供Thought、Action、Action Input和Observation字段，直到你确定最终答案。
并且，每次调用工具后，必须等到Observation字段返回结果后，才能进行下一轮的Thought、Action、Action Input和Observation字段的输出。

再次重申，不要修改以上模板的字段名称！

开始吧！

Question: {input} 
Thought:{agent_scratchpad}
"""


# 工具描述
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_score_by_name",
            "description": "使用该工具获取指定员工的绩效评分，需要提供员工的姓名",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "员工姓名"
                    }
                },
                "required": ["name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generating_performance_reviews",
            "description": "根据输入的员工评价，生成员工的绩效评语，需要提供员工的绩效评分",
            "parameters": {
                "type": "object",
                "properties": {
                    "estimation": {"type": "string", "description": "员工的评价"}
                },
                "required": ["estimation"]
            }
        }
    }
]

client = OpenAI(
    api_key=os.getenv("deepseek"),  # Deepseek 的 apikey 已经保存到了系统变量，从中获取
    base_url="https://api.deepseek.com"
)

def chat_llm(messages):
    """带工具调用的对话"""
    response = client.chat.completions.create(
        model="deepseek-flash",  # 指定模型名称
        messages=messages,  # 对话信息列表
        tools=tools,  # 可用工具列表
        tool_choice="auto"  # 工具调用模式，auto 表示 agent 自己选择是否调用工具
    )
    return response

def get_score_by_name(name: str) -> str:
    """工具 1：根据员工名称获取绩效评分"""
    if name == "张三":
        return "name:张三, 绩效评分:92.6"
    elif name == "李四":
        return "name:李四, 绩效评分:88.4"
    else:
        return "未找到该员工的绩效评分"

def generating_performance_reviews(estimation: str) -> str:
    """工具 2：根据传入的员工名称，生成绩效评语"""
    completion = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": "你是一个称职的公司领导，请根据我给你的员工评价，生成一段50字左右的员工评语，诚恳真切。"},
            {"role": "user", "content": estimation}
        ]
    )
    return completion.choices[0].message.content


print("===============================员工绩效管理 Agent（ReAct 文本版）===============================")
query = "请问张三和李四谁的绩效更好？并给予绩效更高的那个员工以赞扬的绩效评价，给予绩效更低的那个员工以鼓励的绩效评价。"
prompt = ReAct_Prompt.replace("{tools}", json.dumps(tools)).replace("{input}",query)

messages = [{"role": "user", "content": prompt}]

while True:
    response = chat_llm(messages)
    response_text = response.choices[0].message.content
    # print("\nLLM 回复：\n", response_text)
    # 获取最终回复
    final_answer_match = re.search(r'Final Answer:\s*(.*)', response_text, re.DOTALL)
    if final_answer_match:
        final_answer = final_answer_match.group(1)
        print("\n✅ 最终答案：",final_answer)
        break
    # 将第一轮的回复添加到聊天信息中
    messages.append(response.choices[0].message)
    # 获取工具调用的结果
    action_match = re.search(r'Action:\s*(\w+)', response_text)
    action_input_match = re.search(r'Action Input:\s*({.*?}|".*?")', response_text, re.DOTALL)
    # 如果调用了工具，则根据工具名称和输入参数调用相应的函数，并将结果作为 Observation 返回给 LLM
    if action_match and action_input_match:
        tool_name = action_match.group(1)
        params = json.loads(action_input_match.group(1))
        observation = ""
        if tool_name == "get_score_by_name":
            observation = get_score_by_name(params["name"])
            print("人类的回复： Observation：", observation)
        elif tool_name == "generating_performance_reviews":
            observation = generating_performance_reviews(params["estimation"])
            print("人类的回复： Observation：", observation)
        messages.append({"role": "user", "content": f"Observation: {observation}"})