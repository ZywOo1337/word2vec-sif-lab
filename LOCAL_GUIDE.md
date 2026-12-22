# Word2Vec 与 SIF 课程实验提交包

本次提交以 `课程设计报告_论文增强版.docx` 为准，沿用湖南工商大学课程报告模板，保留封面、校徽和评审表。封面姓名、学号、专业、班级、指导教师和职称留空供本人填写。正文按研究问题、方法、实验设计、结果、讨论与结论组织，覆盖六项课程任务；附录保留前5条向量及12组完整评论原文。结论同时作为课程要求的300～400字结果分析，共367字符、316个汉字。

论文增加两因素四条件消融、STS人工评分基准、簇级配对自助区间、28组开发集参数配置、体裁分析、严格未见句子诊断、表示几何和5次情感线性探针。所有结果由随附程序实际运行得到；没有将SIF描述为新算法，也没有声称复现原论文全部成绩。

本次实际使用新下载并准备的 Yelp Review Polarity 数据，并非未提供的“实验4既有样本”。从公开 test.csv 的38,000条记录中，以种子20261019、langid英语置信值≥0.90、至少3个清洗词、去除空文本和重复原文的规则抽取正负各2,500条。已经固定 `data/yelp_5000.csv`，再次运行默认复用这一文件。

## 快速复现

建议 Python 3.12，先进入本目录：

```powershell
python -m pip install -r requirements.txt
python test5.py
# 课程实验加论文补充实验
python test5.py --research
# 已有课程输出时，仅重跑论文补充实验
python test5.py --research-only
```

默认命令保留作者原始项目，自动生成 `SIF_python3`，执行作者示例，然后计算三种表示、相似度和PCA。完整向量、CSV、PNG、JSON与日志在 `outputs`。增加 `--research` 后还会调用 `research_experiments.py`、`cluster_inference.py` 和 `make_research_figures.py`，补充结果在 `research/results`。已有词向量、固定样本、背景词频和STS文件均随包提供，运行实验不需要联网。`research/unified_run.log` 记录了从统一入口实际完成的一次补充实验。

课程实验程序中原有2,000组随机配对统计，与论文新增19,995组几何诊断使用不同抽样；论文表7对应后者，以 `research/results/yelp_geometry.csv` 为准。

如需重新从原始 test.csv 准备样本，先将 `data/yelp_5000.csv` 移到备份位置，再执行 `python test5.py --prepare-only`。这会按相同种子和筛选规则重新产生样本。使用自有实验4数据时，准备含 text 和 label（0负面、1正面）两列、恰好5,000行的UTF-8 CSV，运行 `python test5.py --input 文件路径`。替换语料后必须重新按内容选择 `data/pairs.json` 中的评论对，并重新生成报告，原报告的数字不能沿用。

## 实验固定设置

- GloVe 6B，50维，400,000词；三种方法都使用同一份输入。
- 背景计数：作者 `auxiliary_data/enwiki_vocab_min200.txt`，在全文件上归一化。
- a=0.001；主方向去除数=1；作者 TruncatedSVD 的 random_state=0、n_iter=7。
- SIF 除以有效词数，不除以权重之和；主方向估计前不中心化。
- 已登录词若缺少背景频率，权重设1；OOV词在三种方法中统一跳过。
- 12组文本对先按内容选定再计算分值；分组不是金标准评分。
- PCA 在相同200条评论上分别中心化拟合；正负各100条，颜色只作观察。

## 输出概览

三种矩阵形状均为 `(5000, 50)`；词次覆盖率 98.50%；作者3条示例输出 `(3, 50)`，前两条余弦 0.408228401。

`outputs/similarity_pairs.csv` 包含每对完整原文、情感标签、原始行号及三种余弦；`outputs/first5_vectors.csv` 为三种方法前5条的前8维；`outputs/method_comparison.csv` 为方法规则与统计对比；NPY为未截断完整矩阵，顺序与固定CSV一致。计算耗时仅为本机单次观测，不包括数据读取和索引构造，也不是性能基准。

## 来源及校验

1. 论文：[Arora 等 ICLR 2017](https://openreview.net/forum?id=SyK00v5xx)。本地下载受OpenReview访问验证限制，阅读了同一ICLR版本的[PDF镜像](https://cdn.jsdelivr.net/gh/xunhs/image_host/history/usr/uploads/2020/03/187467338.pdf)，报告使用原始论文地址引用。
2. 作者源码：[PrincetonML/SIF_mini_demo](https://github.com/PrincetonML/SIF_mini_demo)，下载归档对应提交 `9633e640ee20b588f5f642729b8d41f25dd58fee`。保留MIT LICENSE。
3. GloVe：[Stanford项目页](https://nlp.stanford.edu/projects/glove/)，[官方ZIP](https://nlp.stanford.edu/data/glove.6B.zip)。只下载并解压ZIP首个50维成员的压缩数据，核对其未压缩长度171350079字节及CRC32=2694141891；这不是截断词表。
4. Yelp Polarity：[数据说明](https://huggingface.co/datasets/fancyzhx/yelp_polarity)，[实际下载的fast.ai S3镜像](https://s3.amazonaws.com/fast-ai-nlp/yelp_review_polarity_csv.tgz)。保留原始数据说明 `resources/readme.txt` 和完整 `test.csv`。未在提交包中重复存放166MB的原始压缩包。

SHA-256：

```text
固定样本 7e4f4236e50872998df272370d1dd74fdf1e469c39df0611abe311dfaf40f2b6
词向量   d8f717f8dd4b545cb7f418ef9f3d0c3e6e68a6f48b97d32f8b7aae40cb31f96f
词频     472326d0b31161ecd316f10fdb548f4cd812b6ff0b7c030b6cc0cbaf5de8b7cd
```

## 论文补充实验的协议与产物

- STS正式划分为训练5,749对、开发1,500对、测试1,379对。主方向仅由10,566条去重训练句子拟合，不使用人工分值；开发集只选择一组参数；测试集作评价。正式划分存在句子重叠，严格两端未见子集为1,130对，另行报告。
- 核心四条件为 Average、Average+PC、SIF Weighted、Full SIF，固定a=0.001、k=1。开发集选中的a=0.0003、k=3单列为扩展变体。
- `sts_cluster_metrics.csv` 是正文主结果，`paired_cluster_differences.csv` 是正文配对区间。按共享句子的连通分量重采样，共1,179个簇，最大25对，3,000次重采样。区间以固定向量及投影为条件，未作多重比较校正，不包含重新选参或重新训练资源的不确定性。
- `sts_metrics.csv` 与 `research_summary.json` 的早期自助区间按句子对独立抽样，仅供与簇级结果对照；正文使用簇级区间。`cluster_bootstrap_summary.json` 给出正文采用的抽样单位和交互效应。
- `sts_test_predictions.csv` 保存完整测试原文、人工分数及每种方法的预测，能够独立重算相关系数。`sensitivity_dev.csv` 保存全部28组开发结果，`sts_by_genre.csv` 保存体裁结果，`protocol_checks.csv` 保存探索性变体。
- `yelp_probe.csv` 为5个固定分层80/20划分的线性情感探针，方向与分类器只在各次训练评论上拟合；`probe_split_*.csv` 保存每次划分的评论编号。情感探针与人工语义相似度是不同评价任务。

STS实际下载自[UKP目录](https://public.ukp.informatik.tu-darmstadt.de/reimers/sentence-transformers/datasets/stsbenchmark.tsv.gz)，并与[GLUE发行包](https://dl.fbaipublicfiles.com/glue/data/STS-B.zip)内的original文件逐行核验。三项划分的人工分值完全相同；去掉句子首尾空白后文本全部相同，仅训练集4行有边界空白差异，不影响清洗。来源、哈希与核验计数在 `research/data_source.json`，许可和原始说明分别为 `LICENSE_STS.txt`、`README_STS.txt`。

```text
STS TSV  e15fd8684f9b3950051acf11301ee4dda78aee328b33b56e2b5dde6b2d7a1f93
UKP gzip aa3ae9b0060fdab8a7239df4bed7668086b4181e7cf6e921d086a70f9e42c17e
GLUE ZIP e60a6393de5a8b5b9bac5020a1554b54e3691f9d600b775bd131e613ac179c85
```

图和CSV均使用英文方法名，正文给出中文定义。报告不把Yelp情感标签视为语义相似度真值，也不根据二维颜色分布报告分类优劣。文档排版库不属于实验程序的运行依赖。
