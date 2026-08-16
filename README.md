# Football Player Value Prediction

这是基于 FIFA 22 数据的足球球员市场价值预测项目，也是软件测试综合实验二“持续集成测试”的被测项目。

项目通过数据清洗与特征构建得到建模数据，使用数值特征中位数填充与标准化、类别特征众数填充与独热编码，并支持线性回归、决策树、随机森林及可选的 XGBoost 模型。完整实验入口为 `main.py`，原始数据文件为 `players_22.csv`。

持续集成部分使用 GitHub Actions。每次提交代码或创建 Pull Request 后，工作流会自动完成依赖安装、Python 源码编译检查、pytest 测试、JUnit/HTML 报告生成、wheel 与源码包构建，并将测试报告和打包结果上传为运行产物。详细说明参见 [README_CI.md](README_CI.md)。

## 快速验证

```bash
python -m pip install -r requirements-ci.txt
python -m compileall -q *.py tests
python -m pytest
python -m build
```

持续集成测试使用 `test_data/sample_players.csv`，不依赖完整的 `players_22.csv`，因此能够在较短时间内验证项目核心逻辑。
