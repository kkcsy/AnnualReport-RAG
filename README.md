# AnnualReport-RAG

一个面向企业年报/研报的 RAG 问答项目。项目目标是把 PDF 报告解析成可检索的结构化内容，再结合向量检索、重排序和大模型生成，让用户可以围绕公司报告进行自然语言问答。

## 项目功能

- PDF 年报/研报解析：将报告内容解析为文本、表格和中间结构。
- 表格序列化：把表格转换为更适合检索和大模型理解的文本。
- 文档切分与合并：对解析结果进行清洗、合并和 chunk 切分。
- 向量检索：构建向量库，召回与问题相关的报告片段。
- Rerank 重排序：对候选上下文进一步筛选，提高答案相关性。
- 大模型问答：基于检索上下文生成最终答案。

## 目录结构

```text
.
├── main.py                    # 命令行入口
├── requirements.txt           # Python 依赖
├── setup.py                   # 本地安装配置
├── src/                       # 核心 RAG 流水线代码
│   ├── pdf_parsing.py         # PDF 解析
│   ├── tables_serialization.py# 表格处理
│   ├── retrieval.py           # 检索逻辑
│   ├── reranking.py           # 重排序
│   ├── questions_processing.py# 问题处理
│   ├── prompts.py             # Prompt 模板
│   └── pipeline.py            # 流水线编排
├── data/                      # 示例数据与结果
└── docs/                      # 模块说明文档
```

## 运行环境

建议使用 Python 3.10+。

```bash
pip install -e . -r requirements.txt
```

项目需要通过环境变量配置模型服务密钥，例如：

```bash
OPENAI_API_KEY=your_api_key
GEMINI_API_KEY=your_api_key
DASHSCOPE_API_KEY=your_api_key
```

不要把真实 API Key 提交到 GitHub。

## 使用方式

查看命令行帮助：

```bash
python main.py --help
```

常用流程：

```bash
python main.py download-models
python main.py parse-pdfs
python main.py serialize-tables
python main.py process-reports
python main.py process-questions --config max_nst_o3m
```

也可以直接打开 `src/pipeline.py`，根据需要选择并运行某个阶段。

## RAG 流程

1. 准备 PDF 报告和问题集。
2. 解析 PDF，提取文本、表格和结构化内容。
3. 对报告内容进行合并、清洗和切分。
4. 构建向量数据库。
5. 根据用户问题召回候选片段。
6. 使用 reranking 筛选更相关的上下文。
7. 拼接 prompt，调用大模型生成答案。
8. 输出答案 JSON，用于查看和评估。

## 说明

这是学习和实验性质的 RAG 项目，适合用于理解企业报告问答系统的完整实现流程。PDF、向量库、缓存文件和本地密钥文件建议通过 `.gitignore` 排除，不上传到公开仓库。
