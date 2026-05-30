import os
import openai
import time
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

# 导入工作流（如果文件存在且正确）
try:
    from workflows import concept_graph, fault_graph, exercise_graph, exp_graph, path_graph
    WORKFLOWS_AVAILABLE = True
    print("工作流模块加载成功")
except ImportError as e:
    WORKFLOWS_AVAILABLE = False
    print(f"工作流模块加载失败: {e}")

app = FastAPI()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
client = openai.OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

# 通用问答端点
class Query(BaseModel):
    question: str

@app.post("/ask")
def ask(query: Query):
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": query.question}],
            temperature=0.3,
        )
        return {"answer": response.choices[0].message.content}
    except Exception as e:
        return {"error": str(e)}

# OpenAI 兼容端点（用于 Open WebUI）
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "deepseek-chat"
    messages: List[ChatMessage]
    stream: Optional[bool] = False

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    user_msg = request.messages[-1].content.lower()
    
    if WORKFLOWS_AVAILABLE:
        # 意图识别并调用对应工作流
        if any(kw in user_msg for kw in ["静态工作点", "基尔霍夫", "负反馈", "虚短", "虚断", "概念"]):
            result = concept_graph.invoke({"question": user_msg})
            answer = result["answer"]
        elif any(kw in user_msg for kw in ["截止失真", "饱和失真", "波形削平", "无输出", "发烫", "故障"]):
            result = fault_graph.invoke({"phenomenon": user_msg})
            answer = result["answer"]
        elif any(kw in user_msg for kw in ["计算", "求", "测得", "判断", "习题", "题"]):
            result = exercise_graph.invoke({"question": user_msg})
            answer = result["answer"]
        elif any(kw in user_msg for kw in ["实验步骤", "实验目的", "实验原理", "单管放大", "负反馈实验"]):
            result = exp_graph.invoke({"experiment_name": user_msg})
            answer = result["guidance"]
        elif any(kw in user_msg for kw in ["怎么学", "学习路径", "推荐学习", "先修知识"]):
            result = path_graph.invoke({"topic": user_msg})
            answer = result["path"]
        else:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": user_msg}],
                temperature=0.3,
            )
            answer = response.choices[0].message.content
    else:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": user_msg}],
            temperature=0.3,
        )
        answer = response.choices[0].message.content

    return {
        "id": "chatcmpl-" + str(int(time.time())),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "deepseek-chat",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": answer},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    }

# 模型列表端点（供 Open WebUI 发现）
@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": "deepseek-chat", "object": "model", "created": 1700000000, "owned_by": "deepseek"}
        ]
    }

# 工作流直接调用端点（用于测试和外部集成）
class WorkflowRequest(BaseModel):
    input: str

if WORKFLOWS_AVAILABLE:
    @app.post("/workflow/concept")
    def workflow_concept(req: WorkflowRequest):
        result = concept_graph.invoke({"question": req.input})
        return {"answer": result["answer"]}

    @app.post("/workflow/fault")
    def workflow_fault(req: WorkflowRequest):
        result = fault_graph.invoke({"phenomenon": req.input})
        return {"answer": result["answer"]}

    @app.post("/workflow/exercise")
    def workflow_exercise(req: WorkflowRequest):
        result = exercise_graph.invoke({"question": req.input})
        return {"answer": result["answer"]}

    @app.post("/workflow/experiment")
    def workflow_experiment(req: WorkflowRequest):
        result = exp_graph.invoke({"experiment_name": req.input})
        return {"guidance": result["guidance"]}

    @app.post("/workflow/path")
    def workflow_path(req: WorkflowRequest):
        result = path_graph.invoke({"topic": req.input})
        return {"path": result["path"]}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
