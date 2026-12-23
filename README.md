# GenNet-4M Generals.io 天梯对战独立包

把训练好的 **GenNet-4M（三师兄 `champion_s2b_it1500_ema.npz`，纯稀疏定型，对原版 `Human.exe 11.14` 98.0% 胜率）** 直接以 Bot 身份接入 Generals.io 1v1 天梯或私人房的独立运行包。

- **纯 Python 架构**：不需要 Node.js，不需要 GPU，普通 CPU 稳态单帧推理约 **25 ms**（Generals.io 每拍 500 ms，绰绰有余）。
- **开箱即用**：内置网络代码、特征历史编码、官方 Socket.IO EIO=4 协议客户端与三师兄权重，支持断线自动重连、掉帧防崩、每局自动重新匹配。

---

## 目录结构

```text
gennet-ladder-bot/
├── run_ladder.py                 # 官方天梯 / 私人房主程序
├── start_ladder.bat              # Windows 一键启动脚本
├── config.example.json           # 账号配置模板（复制为 config.json 使用）
├── requirements.txt              # 天梯推理依赖（jax, numpy, websocket-client, requests）
├── gennet/                       # GenNet-4M 推理核心（含 stdin/stdout 独立接口）
├── weights/
│   └── champion_s2b_it1500_ema.npz   # 默认权重：三师兄 98% 胜率 EMA
├── training/                     # 完整模型训练代码（BC + RL + JAX 轻量引擎 + 实验总结）
│   ├── network.py / gameio.py / dataset.py / train.py / ppo.py / filter_data.py ...
│   ├── rl/                       # Stage 2A 买堡训练 & Stage 2B/2C 纯稀疏联赛脚本
│   ├── engine/                   # 轻量 JAX Generals.io 环境引擎
│   ├── smoke/                    # 3 局离线冒烟测试起始图
│   ├── corpus_meta/              # BC 语料 265,338 局完整对局清单 JSON(.gz) 与筛选统计
│   │   ├── bc_corpus_games.json.gz  # 全部 265,338 局 replay_id、分区、视角桶与对局属性（gzip 压缩）
│   │   ├── filter.json           # 831,341 候选局逐步筛除统计与排除 Bot 名单
│   │   ├── manifest.json         # train/val/test 统计与 data.bin SHA-256
│   │   └── integrity.json        # 去重与留出集零泄漏校验记录
│   ├── requirements-cuda.txt     # 云端 GPU (CUDA 12) 训练依赖
│   ├── START.md / DATA.md        # 4090 上云训练开机单与语料格式说明
│   └── EXPERIMENT_SUMMARY.md     # 四代强化学习完整实验方法论与战绩报告
└── LICENSE-engine.txt
```

---

## 快速上手（3 步开打）

### 第 1 步：安装 Python 依赖（推荐 Python 3.13）

```bash
pip install -r requirements.txt
```

先跑一下离线自检，确认权重与 JAX 推理正常（不联网，约 3~5 秒）：

```bash
python run_ladder.py --self-test
```

看到 `全部通过！单帧稳态耗时=...ms` 即表示环境就绪。

### 第 2 步：填入 `user_id` 和 `bot_key`

支持以下任意一种方式（优先级：**命令行 > 环境变量 > `config.json` > 启动时交互输入**）：

- **方式 A（推荐）：配置文件**  
  复制 `config.example.json` 为 `config.json`，把里面的 `user_id`、`bot_key`、`username` 改成你自己的：
  ```json
  {
    "user_id": "你的user_id",
    "bot_key": "你的bot_key",
    "username": "[Bot] GenNet",
    "server": "bot",
    "mode": "1v1",
    "room": "",
    "weights": "",
    "greedy": false,
    "once": false,
    "requeue_delay": 3.0
  }
  ```
- **方式 B：命令行直接传参**（见下方常用命令）
- **方式 C：环境变量**  
  设置 `GENERALS_USER_ID`、`GENERALS_BOT_KEY`、`GENERALS_USERNAME`。
- **方式 D：直接运行后按提示输入**  
  如果没填 `user_id`，程序启动后会直接在终端提示输入 `user_id` 和 `bot_key`。

> **关于 `server`（服务器）与 `bot_key`**：
> - `bot`（默认）：连官方 Bot 专用服 `https://bot.generals.io`（`botws.generals.io`），测试非常方便，`bot_key` 留空也能跑，昵称会自动补 `[Bot]` 前缀。
> - `na`：连正式公服 `https://generals.io`（`ws.generals.io`），需要官方发放的 `user_id` + `bot_key`。

### 第 3 步：启动对战

Windows 用户可以直接双击 `start_ladder.bat`（会优先复用本仓库 `backend\.venv`），或在终端运行：

```bash
# 1. 打 bot.generals.io 1v1 天梯（循环连打）
python run_ladder.py --user-id "你的ID" --bot-key "你的KEY" --server bot --mode 1v1

# 2. 打正式服 generals.io 1v1 天梯（需要官方 bot_key）
python run_ladder.py --user-id "你的ID" --bot-key "你的KEY" --server na --mode 1v1

# 3. 进私人房和自己人机测试（只打一局就加 --once）
python run_ladder.py --user-id "你的ID" --bot-key "你的KEY" --server bot --mode private --room mytest123

# 4. 临时切换其他 GenNet-4M 权重（例如四师兄最新快照）
python run_ladder.py --weights path/to/other_ema.npz
```

---

## 常用参数一览

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--user-id` | Generals.io 账号 `user_id` | 读取 `config.json` |
| `--bot-key` | Generals.io `bot_key`（正式服必填，bot 服可留空） | 读取 `config.json` |
| `--username` | 显示昵称（bot 服自动补 `[Bot] ` 前缀） | `[Bot] GenNet` |
| `--server` | `bot`（`bot.generals.io`）或 `na`（`generals.io` 正式服） | `bot` |
| `--mode` | `1v1`（天梯匹配）或 `private`（私人房） | `1v1` |
| `--room` | 私人房房间号（`--mode private` 时必填） | 空 |
| `--weights` | 自定义 `.npz` 权重路径（94 张量 GenNet-4M 格式） | 内置三师兄权重 |
| `--greedy` | 强制贪心选最大概率动作（**不建议开**，概率采样明显更强） | `false`（采样） |
| `--once` | 打完一局自动退出（不加则自动重新入队连打） | `false` |
| `--quiet` | 减少逐拍日志，只打印开局/终局与回放链接 | `false` |
| `--self-test` | 离线自检权重加载、协议解码与推理速度（不联网） | `false` |

---

## 注意事项

1. **网络代理**：如果在国内连接 `generals.io` 较慢或超时，运行前在终端设置代理环境变量即可（`requests` 与 `websocket-client` 会自动识别）：
   ```powershell
   $env:HTTPS_PROXY="http://127.0.0.1:7897"
   python run_ladder.py
   ```
2. **关于采样解码**：GenNet-4M 评测和强化学习均使用按概率分布采样（默认模式）；加 `--greedy` 容易出现长时间空过，除非做对照测试否则不要加。
3. **地图上限**：模型输入固定支持最大 `24×24` 地图（覆盖几乎全部 1v1 天梯图）；如在自定义私人房遇到超大地图，客户端会自动安全降级为等待，不会崩溃。
4. **纯推理子进程接口**：仍完整保留 `python -m gennet --smoke` 和 `python -m gennet --seed 42` 的 stdin/stdout JSONL 协议，方便其他外部程序直接调用。

---

## 模型训练与复现说明（`training/`）

`training/` 目录包含从零训练 **GenNet-4M** 及各代强化学习演进的全部源码（约 45 个文件，未打入 500MB 的 BC 原始语料以保持包体轻便）：

- **继续做纯稀疏强化学习微调（Stage 2B / 2C）**：**不需要 BC 语料**！在 Linux + CUDA 12 GPU 环境下：
  ```bash
  cd training
  pip install -r requirements-cuda.txt
  # 参考 rl/start_rl04_stage2b.sh 或 rl/start_rl05_apex.sh，指定 ../weights/champion_s2b_it1500_ema.npz 作为起点开训
  ```
- **从零重训行为克隆（Stage 1 BC）**：将仓库中 `bots/z@@@@@c/corpus/`（或 `bots/z@@@@@c/GenNet-4090.zip` 内的 `corpus/data.bin` 与 `corpus/index.tsv`）放到 `training/corpus/`，然后按 `training/START.md` 执行 `bash run4090.sh pilot` / `resume`。
- **完整实验设计、避坑复盘与超参细节**：直接阅读 `training/EXPERIMENT_SUMMARY.md`。

### BC 语料清单与筛选条件（`training/corpus_meta/`）

`training/corpus_meta/bc_corpus_games.json.gz`（gzip 压缩的标准 JSON，Python 可直接用 `gzip.open` 读取）收录了全部入选 **265,338 局**（训练 `261,338` / 验证 `2,000` / 测试 `2,000`）的官方 `replay_id`、分区、合格视角桶、拍数、棋盘尺寸、胜负及轨迹去重哈希，具体筛选脚本见 `training/filter_data.py`，硬性筛选条件如下：

1. **基础合法性与规则过滤**（831,341 候选局 → 462,164 进入重放）：
   - **回放版本**：官网 `.gior` 格式版本 `v8 ~ v19`（`val` / `test` 严格仅取自 `v16 / v18 / v19`，确保离线评测 100% 对齐最新官网规则；`v8 ~ v15` 全部进入 `train`）。
   - **标准 1v1 棋盘与地形**：2 名玩家，棋盘宽高均为 `17 ~ 23`，排除一切特殊模式/变体（沼泽、沙漠、瞭望塔、特殊速度等），中立城初始守军严格在 `40 ~ 50` 之间，无越界或重叠地形。
   - **对局长度**：总拍数 `60 <= T <= 1,500` 半拍。
   - **零泄漏隔离**：剔除留出测试集（旧 600 局评测集 + 3 局联调固定图），按对局 ID 与轨迹 SHA-256 严格去重。
2. **原生引擎逐拍核验**（462,164 → 348,356 通过）：
   - 用当前标准规则逐拍重放所有动作，剔除旧先手规则冲突/非法移动（112,560 局）及终局歧义局（1,248 局）；仅保留正常攻王终局（`capture`）或有唯一离开方的投降终局（`resign`，且无提前挂机）。
3. **三桶合格视角门槛**（348,356 → **265,338 局 / 302,957 个训练视角**）：
   - **通用活跃度门槛**：目标方未提前离开/投降，且**非等待动作比例 >= 80%**（`non_wait_moves / T >= 0.8`）。
   - **桶 A（高星胜方，158,552 视角）**：己方星级 `>= 65` 且为胜方，用户名不含 `bot` 且不在已知机器账号排除名单内（排除 `Average Joe`、`zero v3`、`zzd_bot` 等，详见 `filter.json`）。
   - **桶 B（高星败方，35,225 视角）**：己方星级 `>= 70`、为败方且对局长度 `T >= 180` 拍，同样排除机器账号。
   - **桶 C（`Human.exe`，109,180 视角）**：用户名精确匹配 `Human.exe`（不限胜负）。
   - 训练采样配比约 **45% 高星胜方（A）+ 15% 高星败方（B）+ 40% `Human.exe`（C）**；同一局若双方都合格，两个视角强制落入同一 `split`，杜绝跨集泄漏。


