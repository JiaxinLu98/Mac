# M5 Pro：用新 kernel 重测，加 Metal 原生基线（2026-12-12）

库里的 kernel 换成了新版（每个 workgroup 512 个线程，每个线程 15 个元素），所以论文里 Apple 的三组数字都要重测。这次还多一项：同一算法的 Metal 原生版本。

| 论文位置 | 内容 | 在哪跑 |
|---|---|---|
| Fig 5(b) | 交集微基准 1M–128M，e6 | Chrome |
| Table V 和表下那句 e6 | 4-step 对 2-step，e2 测交集和并集，e6 只测交集 | Chrome |
| Fig 7 | ECLAT：chess、kosarak、webdocs | Chrome |
| 新增：原生基线 | 同一算法的 Metal 版，交集 1M–128M，e6 | `metal_port/` |

所有步骤都由一个脚本按顺序跑完，见第 2 节。

## 为什么要加 Metal 版

审稿人要我们在非 NVIDIA 平台上也比一个原生实现。在 NVIDIA 上，我们拿 Chrome 跑的 WebGPU 版和同一算法的 CUDA 版比。`metal_port/` 是这个 CUDA 版逐行翻成的 Metal（MSL）：

- 两个 kernel 和 Chrome 里跑的 WGSL 一样：DPI 每个 SIMD group 算一条对角线，Lookback 每个 threadgroup 512 个线程 × 每个线程 15 个元素。
- 和 CUDA 版的区别只有 MSL 本身要求的两处：
  - threadgroup 内存只能在 kernel 里声明，所以 kernel 主体写成模板函数。
  - 设备内存的原子操作只有 relaxed，也没有对应 CUDA `__threadfence()` 的写法。这里也用不着：Lookback 的标志和数值放在同一个 32 位原子字里，Chrome 里跑的 WGSL 同样没有这个 fence。
- 测法和 Chrome 完全一样：每个尺寸先做 1000 ms 无关的 GPU 负载预热，再 10 次预热运行，再 100 次计时运行，一共 3 个进程。每个尺寸都和 CPU 结果逐个元素比对。
- 计时用每个 compute encoder 开头和结尾的 GPU 时间戳。Chrome 的 timestamp query 在 Metal 上用的也是这个。时间戳的单位用 command buffer 的 GPU 时间校准。
- 我在 Windows 上只做了语法检查，没有在 Mac 上编译过，这台机器是第一次。

## 0. 准备（约 5 分钟）

在九月那个目录里拉新代码。数据在 `public/data` 和 `public/fimi`，不受 git 管，会原样留着。九月最后用的是 `m5pro-split-dispatch` 分支，这次要切回 `main`：

```bash
cd <九月那个 webgpu_library 目录>
git fetch origin
git checkout main
git pull
npm install
bash apple_upload/link_data_mac.sh .
```

- 最后一条只检查数据，最后应该打印 `all data present`。
- 如果提示缺文件，按缺的补：
  - 数组：`bash apple_upload/gen_micro_data_mac.sh "e2 e6"`
  - ECLAT：`bash scripts/download_fimi.sh`，然后 `node --max-old-space-size=8192 scripts/convert_fimi_to_tidsets.js public/fimi/webdocs.dat`（要几分钟）
- 如果 `git checkout main` 因为本地改动报错，就 clone 到一个新目录，再把九月的数据链接过来：

  ```bash
  git clone https://github.com/JiaxinLu98/Mac.git ~/webgpu_a5 && cd ~/webgpu_a5
  npm install
  bash apple_upload/link_data_mac.sh <九月那个目录>
  ```

- 如果已经用 12-10 的 tarball 跑过一部分，把那个目录里的 `apple_logs/` 整个拷到这里。那些 Chrome 结果仍然有效，已经跑完的步骤会自动跳过。

## 1. 编译 Metal 版（约 1 分钟）

```bash
xcode-select --install          # 只有没装过 Xcode 命令行工具时才需要
bash metal_port/build_metal_mac.sh
```

脚本编译完会做三次完整比对：随机 1M 数据分别用 512×15 和 256×15，再加 16M 的数据文件。应该看到：

- `[device] {"name":"Apple M5 Pro", ... "stageBoundaryCounters":true,"timing":"counters"}`
- `[kernel]` 里 `lookback_512` 那行的 `maxTotalThreadsPerThreadgroup` 不小于 512，`threadExecutionWidth` 是 32
- 一行 `Tick length: ...`
- 三次 `PASSED`，最后是 `build and checks OK`

如果编译报错，或者出现 `WARNING ... using 256 x 15`，把全部输出发我。

## 2. 运行（约 1 小时 15 分钟）

```bash
bash apple_upload/run_all_mac.sh
```

请接上电源，合上其他程序，中途不要用机器。

脚本按下面的顺序跑。中断以后再运行同一条命令，已经跑完的步骤会自动跳过。

1. 三轮，每轮依次是：Chrome 微基准、Chrome 融合 e2、Chrome 融合 e6、Metal 微基准，都只跑 1M–64M。
   - 每个尺寸先做 1000 ms 无关的 GPU 负载预热，再 10 次预热运行，再 100 次计时运行。
2. Chrome ECLAT，一个进程：三个数据集，3 次预热加 10 次计时。
3. 最后跑 128M：Chrome 微基准、Metal 微基准、Chrome 融合 e2、Chrome 融合 e6，各 3 个进程。

Metal 版还没编译时，Metal 的步骤会被跳过，Chrome 的步骤照常跑。之后编译好再运行一次同一条命令，就只补跑 Metal 的步骤。

## 3. 关于 128M（九月的死锁）

- 九月的旧 kernel 每个 workgroup 只处理 3,072 个元素。128M 需要 83,334 个 workgroup，超过 65,535，只能用 65535×2 的二维网格，在 M5 Pro 上会死锁。
- 新 kernel 每个 workgroup 处理 7,680 个元素，128M 只需 33,334 个 workgroup。一次一维 dispatch 就够了，和 64M 的情形一样，不再需要九月的拆分方案。Metal 版也是这样一次一维 dispatch。
- 保险起见，128M 还是放在最后跑。脚本会先确认 1M–64M 的日志里是 512×15，确认了才跑 128M。
  - 如果退回了 256×15，脚本会跳过 128M 并提示。
- 每一步开始前，脚本都会确认 GPU 空闲。日志超过 5 分钟没有新输出，就判定为卡住，中止整个序列。
  - 如果真的卡住，请重启机器，然后把 `apple_logs/` 发我，先不要继续跑。

## 4. 请顺手确认

- Chrome 日志开头：
  - `[adapter] {... "vendor":"apple" ...}` 和 `subgroups = supported`
  - `dpiSubgroupSize = 32 (measured)`
  - 微基准是 `Lookback tile 512x15`，融合是 `tile 512x15 (4-step) and 512x15 (2-step)`，ECLAT 是 `[eclat] in-place kernel tile 512x15`
- Metal 日志 `m5pro_metal_micro_*.log`：每个尺寸都是 `"check":"PASS"`、`"tile":"512x15"`、`"timing":"counters"`。

## 5. 回传

```bash
tar -czf apple_logs_a5_$(date +%F).tar.gz apple_logs
```

把这个文件发我即可。每一行 `[micro-result]`、`[fusion-result]`、`[eclat-result]` 都包含每一次运行的原始时间，波动可以直接从日志算出来。

## 可能出问题的地方

1. **Metal 版编译不过，或者比对是 `FAIL`：** 把 `build_metal_mac.sh` 的全部输出发我。Chrome 的步骤不受影响，可以先跑。
2. **无头 Chrome 不给 WebGPU：** 日志末尾会提示找不到结束标记。这时可以手动跑：
   - 先 `npm run serve`。
   - 再用 Chrome 打开日志里打印的那个网址。
   - 等页面输出 `[bench-done]`（ECLAT 是 `[eclat-done]`），把控制台内容存成文件发我。
3. **散热：** 三个进程连着跑，机器会热。请保持盖子打开。
4. **没有管理员权限：** Chrome 放在 `~/Applications` 也能找到，或者用 `CHROME=<路径>` 指定。
