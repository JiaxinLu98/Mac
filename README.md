# WebGPU-Sets experiments for the M5 Pro

这个仓库只用来把 IPDPS 论文里 Apple 平台要重跑的实验传到 MacBook 上，不是完整的库仓库。

## 在 Mac 上怎么开始

已经有九月 clone 的目录：

```bash
cd <九月那个目录>
git fetch origin && git checkout main && git pull
cat apple_upload/README_mac.md
```

新机器：

```bash
git clone https://github.com/JiaxinLu98/Mac.git webgpu_library
cd webgpu_library
cat apple_upload/README_mac.md
```

`apple_upload/README_mac.md` 里写了要跑哪些实验、每一步的命令，以及可能出问题的地方。

## 仓库里有什么

| 目录 | 内容 |
|---|---|
| `apple_upload/` | 跑实验的脚本和中文说明 |
| `metal_port/` | 同一个交集算法的 Metal 版（原生基线），以及编译和运行脚本 |
| `src/` | 浏览器端的库和实验代码，Chrome 的实验都在这里跑 |
| `scripts/` | 生成微基准数据、下载 FIMI 数据、转换 tidset 的脚本 |

九月用过的 wgpu-native 程序（`eclat_cpp/`、`set_intersection_cpp/`）这次用不到，已经从 main 删掉，git 历史里还在。

## 数据不在仓库里，都在 Mac 上准备

```bash
bash scripts/download_fimi.sh                    # ECLAT 数据，下载到 public/fimi（webdocs 1.48 GB）
node --max-old-space-size=8192 scripts/convert_fimi_to_tidsets.js public/fimi/webdocs.dat
bash apple_upload/gen_micro_data_mac.sh "e2 e6"  # 微基准数组，约 4 GB
```

九月的目录里已经有的数据会原样留着，`bash apple_upload/link_data_mac.sh .` 会检查还缺什么。

## 跑完之后

把 `apple_logs/` 打包发回：

```bash
tar -czf apple_logs_a5_$(date +%F).tar.gz apple_logs
```
