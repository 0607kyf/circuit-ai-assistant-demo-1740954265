import os
import openai
from typing import TypedDict
from langgraph.graph import StateGraph, END

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
client = openai.OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

# 1. 概念讲解
class ConceptState(TypedDict):
    question: str
    answer: str

def concept_node(state: ConceptState):
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": state["question"]}],
        temperature=0.3,
    )
    state["answer"] = resp.choices[0].message.content
    return state

concept_builder = StateGraph(ConceptState)
concept_builder.add_node("explain", concept_node)
concept_builder.set_entry_point("explain")
concept_builder.add_edge("explain", END)
concept_graph = concept_builder.compile()

# 2. 故障排查
class FaultState(TypedDict):
    phenomenon: str
    answer: str

def fault_node(state: FaultState):
    prompt = f"""你是电路故障分析专家。故障现象：{state['phenomenon']}
请回答：
- 可能原因：
- 排查步骤（数字列表）：
- 测量建议："""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    state["answer"] = resp.choices[0].message.content
    return state

fault_builder = StateGraph(FaultState)
fault_builder.add_node("diagnose", fault_node)
fault_builder.set_entry_point("diagnose")
fault_builder.add_edge("diagnose", END)
fault_graph = fault_builder.compile()

# 3. 习题解析
class ExerciseState(TypedDict):
    question: str
    answer: str

def exercise_node(state: ExerciseState):
    prompt = f"解答习题并给出答案和解析：{state['question']}"
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    state["answer"] = resp.choices[0].message.content
    return state

exercise_builder = StateGraph(ExerciseState)
exercise_builder.add_node("solve", exercise_node)
exercise_builder.set_entry_point("solve")
exercise_builder.add_edge("solve", END)
exercise_graph = exercise_builder.compile()

# 4. 实验指导
class ExperimentState(TypedDict):
    experiment_name: str
    guidance: str

def experiment_node(state: ExperimentState):
    prompt = f"提供《{state['experiment_name']}》实验的目的、步骤、注意事项。"
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
    )
    state["guidance"] = resp.choices[0].message.content
    return state

exp_builder = StateGraph(ExperimentState)
exp_builder.add_node("guide", experiment_node)
exp_builder.set_entry_point("guide")
exp_builder.add_edge("guide", END)
exp_graph = exp_builder.compile()

# 5. 学习路径
class PathState(TypedDict):
    topic: str
    path: str

def path_node(state: PathState):
    prompt = f"为学习「{state['topic']}」推荐学习路径，包括先修知识、核心内容、实验建议。"
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
    )
    state["path"] = resp.choices[0].message.content
    return state

path_builder = StateGraph(PathState)
path_builder.add_node("recommend", path_node)
path_builder.set_entry_point("recommend")
path_builder.add_edge("recommend", END)
path_graph = path_builder.compile()

print("All workflows loaded")
