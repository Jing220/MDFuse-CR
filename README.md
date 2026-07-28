# MDFuse-CR

MDFuse-CR 是一个面向多模态遥感云去除任务的 PyTorch 项目。模型使用 Sentinel-1 SAR 数据和有云 Sentinel-2 光学数据作为输入，预测无云 Sentinel-2 RGB 图像。

## 数据集

本项目使用公开数据集 SEN12MS-CR。官方页面：

- https://patricktum.github.io/cloud_removal/sen12mscr/

官方说明中，SEN12MS-CR 包含 Sentinel-1 SAR、有云 Sentinel-2、无云 Sentinel-2 三类配准影像，覆盖 175 个 ROI，共 122,218 个 256 x 256 patch triplets。官方页面提供网页下载、补充 split 文件下载，以及 wget/rsync 命令示例：

```bash
wget "ftp://m1554803:m1554803@dataserv.ub.tum.de/ROIs1158_spring_s1.tar.gz"
rsync -chavzP --stats rsync://m1554803@dataserv.ub.tum.de/m1554803/ .
```

建议将数据解压到项目根目录外，或放到被 `.gitignore` 忽略的 `data/SEN12MS-CR/` 下。代码默认读取如下目录结构：

```text
data/SEN12MS-CR/
  s1/
  s2_cloudfree/
  s2_cloudy/
```

数据列表 CSV 需要包含训练、验证、测试划分和文件名。当前 dataloader 使用的列含义为：

```text
split,s1_dir,s2_cloudfree_dir,s2_cloudy_dir,s1_file,s2_cloudfree_file,s2_cloudy_file
```

其中 `split` 为 `1` 表示训练、`2` 表示验证、`3` 表示测试；目录列通常为 `s1`、`s2_cloudfree`、`s2_cloudy`。

## 环境配置

推荐在 Linux + CUDA 环境下运行。

```bash
conda create -n mdfuse-cr python=3.10
conda activate mdfuse-cr
pip install -r requirements.txt
```

如果需要使用仓库内的 Mamba/Causal Conv1d CUDA 扩展，可在对应目录中按本机 CUDA、PyTorch 版本重新编译安装：

```bash
cd causal-conv1d
pip install .

cd ../mamba
pip install .
```

## 训练

准备训练列表，例如 `splits/trainval.csv`，并确认数据根目录路径正确：

```bash
python codes/train_CR_net.py \
  --input_data_folder ./data/SEN12MS-CR \
  --data_list_filepath ./splits/trainval.csv \
  --checkpoints_dir ./checkpoints \
  --save_model_dir ./checkpoints \
  --batch_sz 2 \
  --gpu_ids 0 \
  --display_id -1
```

训练权重会保存到 `checkpoints/`。该目录默认不纳入 git。

## 测试

准备测试列表，例如 `splits/test.csv`，并指定训练得到的模型权重：

```bash
python codes/test_CR.py \
  --input_data_folder ./data/SEN12MS-CR \
  --data_list_filepath ./splits/test.csv \
  --model_path ./checkpoints/net_CR.pth \
  --batch_sz 1 \
  --gpu_ids 0
```

脚本会输出 MAE、SAM、PSNR、SSIM 四个指标。

## 代码结构

```text
codes/
  train_CR_net.py       # 训练入口
  test_CR.py            # 测试入口
  dataloader.py         # SEN12MS-CR 数据读取
  model_CR_net.py       # 训练模型封装
  net_CR_RDN.py         # 云去除网络
  metrics.py            # 评价指标
mamba/                  # Mamba 相关源码
causal-conv1d/          # causal-conv1d 扩展源码
util/                   # 可视化和工具函数
```

## 注意事项

- 本仓库不包含数据集、训练权重、测试结果、虚拟环境、本地路径配置和个人实验记录。
- 数据集和模型权重请从官方来源或自行训练获得。
- 如需复现实验，请确保 CSV 文件中的相对目录和文件名与本地 SEN12MS-CR 解压结构一致。
