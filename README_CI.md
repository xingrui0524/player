# 实验二：持续集成测试

本项目使用 GitHub Actions 组织 Python 项目的持续集成流程。每次向 `main` 或
`master` 分支提交代码、创建 Pull Request，或者手动触发工作流时，CI 会依次完成：

1. 检出项目代码；
2. 配置 Python 3.12 并缓存依赖；
3. 安装项目与测试依赖；
4. 使用 `compileall` 检查全部 Python 源码和测试代码能否编译；
5. 使用 pytest 执行自动化测试，生成 JUnit XML 和 HTML 报告；
6. 使用 `python -m build` 生成 wheel 与源码包；
7. 将测试报告和打包结果保存为 GitHub Actions Artifacts。

## 本地执行

```bash
python -m pip install -r requirements-ci.txt
python -m compileall -q *.py tests
mkdir -p reports
python -m pytest --junitxml=reports/junit.xml \
  --html=reports/pytest-report.html --self-contained-html
python -m build
```

完整模型实验仍使用根目录下的 `players_22.csv`。持续集成测试使用
`test_data/sample_players.csv`，以便在不上传完整数据集、不执行耗时的四模型训练的情况下，
快速验证数据读取、清洗、特征构建、预处理、数据划分、基础训练和评价逻辑。
