# Circuit AI Assistant - 电路基础课程智能助教

基于 FastAPI + LangGraph + DeepSeek API 的电路课程智能问答系统，提供概念讲解、故障排查、习题解析、实验指导、学习路径推荐五大工作流，支持 Docker 一键部署。

## 功能特性

- **概念讲解工作流**：解释电路基本概念（静态工作点、基尔霍夫定律等）
- **故障排查工作流**：结构化输出现象→原因→排查步骤→测量建议
- **习题解析工作流**：自动解答电路习题，给出答案和解析
- **实验指导工作流**：提供实验目的、原理、步骤及常见问题
- **学习路径推荐工作流**：根据学习主题推荐学习路线
- **工具调用**：支持欧姆定律计算、增益计算等
- **OpenAI 兼容 API**：可直接接入 Open WebUI 等前端
- **容器化部署**：Docker Compose 一键启动

## 技术栈

- FastAPI (后端框架)
- LangGraph (工作流编排)
- DeepSeek API (大模型)
- Docker & Docker Compose
- Open WebUI (可选前端)

## 快速开始

### 前置要求

- Docker & Docker Compose
- DeepSeek API Key（从 [platform.deepseek.com](https://platform.deepseek.com) 获取）

### 1. 克隆仓库

```bash
git clone https://github.com/你的用户名/circuit-ai-assistant.git
cd circuit-ai-assistant
2. 配置环境变量
bash
cp .env.example .env
# 编辑 .env，填入你的 DEEPSEEK_API_KEY
3. 启动服务
bash
docker compose up -d
等待镜像拉取和构建完成。

4. 验证服务
bash
curl http://localhost:8000/v1/models
应返回模型列表。

5. 访问 Open WebUI（可选）
浏览器打开 http://你的服务器公网IP:3000，注册账号后添加模型连接：
http://host.docker.internal:8000/v1，即可对话。

API 使用示例
概念讲解工作流
bash
curl -X POST http://localhost:8000/workflow/concept \
  -H "Content-Type: application/json" \
  -d '{"input":"什么是静态工作点？"}'
故障排查工作流
bash
curl -X POST http://localhost:8000/workflow/fault \
  -H "Content-Type: application/json" \
  -d '{"input":"共射放大电路输出波形顶部削平"}'
其他工作流类似（/workflow/exercise, /workflow/experiment, /workflow/path）。

项目结构
text
.
├── app.py               # FastAPI 主应用
├── workflows.py         # LangGraph 工作流定义
├── requirements.txt     # Python 依赖
├── Dockerfile           # 后端镜像构建
├── docker-compose.yml   # 容器编排
├── .env.example         # 环境变量示例
├── .gitignore
└── README.md
许可证
MIT
