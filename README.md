# Analyst Recommendations → Portfolio

这个 Langflow 项目用基本面、技术面和新闻三个专家生成股票观点。经理先给出独立推荐，再参考 IBES 共识调整，最后用 Markowitz 方法构建投资组合。

## 查看已有结果

下载仓库后，在浏览器打开 `Research_Report.html`。报告内嵌图表，无需安装 Python、准备数据或配置 API 密钥。报告中的结果和冻结哈希来自原始实验。按下文重新训练时，程序会依据本地配置生成自己的冻结文件。

## 在本地运行

需要 **Python 3.12**、项目原始的 `open/` 和 `full/` 两套 Parquet 数据，以及可调用 `gpt-5.6-luna` 的 OpenAI API 密钥。当前版本固定使用这个模型。请通过课程或数据提供方授权的渠道取得数据。

### 安装

在包含 `pyproject.toml` 的项目根目录打开终端。

**macOS / Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[langflow,test]'
cp .env.example .env
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[langflow,test]'
Copy-Item .env.example .env
```

用文本编辑器打开本地 `.env`，在 `OPENAI_API_KEY=` 后填写自己的密钥。把两套数据放到项目根目录下的 `open/` 和 `full/`，让各自的 `decision_dates.parquet` 等文件直接位于对应目录下。数据已保存在其他位置时，可以在 `config.json` 中修改 `open_dir` 和 `full_dir`。Windows 路径可用正斜杠，例如 `C:/Users/your-name/data/open`。

### 训练并启动 Langflow

**macOS / Linux**

```bash
.venv/bin/python -m analyst_portfolio.cli train
.venv/bin/python build_flow.py
.venv/bin/python launch_local.py
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m analyst_portfolio.cli train
.\.venv\Scripts\python.exe build_flow.py
.\.venv\Scripts\python.exe launch_local.py
```

`train` 用 `open/` 拟合并保存冻结参数，无需调用模型 API。修改数据路径后需重新执行 `train`，因为冻结文件会校验配置。

打开 [本地 Langflow](http://127.0.0.1:7860)。在项目页选择 **Upload a flow**，导入刚生成的 `Analyst_Portfolio_Langflow.json`。它与仓库里的 `Agent_Langflow.json` 是同一流程，生成版把 **Project directory** 填成了你的项目绝对路径。流程有自定义 Python 组件，导入的 Langflow 实例需使用上述 Python 环境并允许自定义组件。

在 **Playground** 输入下列 JSON，从单支股票的解释开始。首次联网调用模型可能产生 API 费用。

```json
{"date":"2026-03-02","role":"core","explain":true,"ticker":"AAPL","rating":"Strong Buy"}
```

运行同一日期的全组合，将输入换为 `{"date":"2026-03-02","role":"core","explain":false}`。解释模式支持 `Strong Buy / Buy / Hold / Sell / Strong Sell`，其中给定评级用作解释输入。价格和技术指标取自决策日前一交易日。解释模式不加入推荐组合回测。

## 测试和复现实验

使用上述虚拟环境的 Python，在项目根目录运行以下命令。完整测试需要配置数据并生成冻结文件。测试无需调用模型 API。

```bash
python -m pytest tests -q
python -m analyst_portfolio.cli evaluate
python -m analyst_portfolio.cli report
```

`evaluate` 调用模型并生成新的回测结果。随后运行 `report` 会更新本地报告文件。原始实验使用 `open/` 开发与校准数值收益先验，标签截止于 2026-02-16，GPT 基础模型权重保持原样。`full/` 用于测试期的决策输入和收益评估。主报告覆盖 2026 年 3–9 月七个决策日，10 月和医疗保健分别通过 `evaluate --conditional` 和 `evaluate --role transfer` 运行。

Git 会忽略本地 `.env`、原始数据、本地生成的流程和 `artifacts/` 运行产物。通过网页手动上传时，请直接使用初始分享包里的文件。参考项目见 [Multi-Agent-Analyst](https://github.com/AgenticsFintekColumbia/Multi-Agent-Analyst) 和 [portfolio-construction](https://github.com/AgenticsFintekColumbia/portfolio-construction)。
