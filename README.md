# z@@@@@@c

**端到端 Generals.io 1v1 迷雾策略-价值神经网络**（4.25M 参数｜零搜索｜零手工规则｜CPU 稳态推理 ~25 ms/帧）

`z@@@@@@c` 是一个直接从合法迷雾观测映射到动作分布与胜率估计的纯神经网络智能体（内部推理模块 `gennet`）。整个训练流程（行为克隆 + 多阶段强化学习演进）仅在**单张 RTX 4090** 上耗时约 **15 小时**完成，解决了 Generals.io 强化学习中“前期防快攻与中后期买堡运营难以兼得”的经典死锁。

---

## 一、这是什么 & 战绩如何

### 核心特性
- **严格部分可观测（无作弊视角）**：只接收官网标准的合法迷雾观测帧与公开计分板，通过内部递推记忆追踪历史探索、敌军残影与 512 拍兵力/领地曲线。
- **紧凑高效的 4.25M 主干**：
  - **空间编码**：24×24 填充棋盘上的深度可分离卷积（Depthwise Conv + SwiGLU）提取局部战术特征，下采样为 12×12 = 144 个空间 token；
  - **时序与全局编码**：1D 卷积压缩 512 拍计分板历史为 4 个时序 token，与全局状态 token、价值 token 拼接为 150 个 token；
  - **全局推理与解码**：5 层带 2D RoPE 的 Transformer 进行全局推演，上采样与浅层特征融合后输出 **4,609 维合法动作分布**（24×24 网格四向全兵/分半移动 + 等待）及 **128 分箱 HL-Gauss 价值头**。
- **轻量实时推理**：仅依赖 `jax` 与 `numpy`，无需 GPU，普通 CPU 单帧推理约 **25 ms**（官网每拍 500 ms），可直接挂机打天梯。

### 实战战绩
- **Generals.io 官方 1v1 天梯（ID：`z@@@@@@c`）**：**85.7 星，排名第 6**
- **离线公平迷雾评测（对阵原版 `Human.exe 11.14`，50 张留出验证图 × 双座 = 100 局）**：**98 胜 2 负 0 平（98.0% 胜率）**，绿方 49 胜 / 红方 49 胜，**第 400 拍后 46 战全胜（100%）**。

各代模型在同一留出验证集上对阵原版 `Human.exe 11.14` 的演进对比：

| 演进阶段 | 核心方法 | 对原版 `Human.exe 11.14`（100 局） | `<600` 拍胜率 | `>=600` 拍胜率 | 场均买堡 | 风格特点 |
|---|---|---:|---:|---:|---:|---|
| **Stage 1 · BC** (`bc01`) | 1 亿帧行为克隆预训练 | *对 Human90 采样 23.3%* | — | — | `0.73` 座 | 开局微操合格，价值头过拟合 |
| **Stage 2 · RL v1** (`rl01`) | 流式 PPO + 传统 PBRS | `68W / 29L / 3D` (**69.5%**) | `98.4%` | `24.4%` | `0.01` 座 | 极致零城快攻，后期经济崩盘 |
| **Stage 2A · RL v2** (`rl04_macro`) | **非归零零和势能** + 均匀抽样 | `184W / 16L / 0D` (**92.0%**) *(200 局)* | `95.3%` | `72.4%` | `1.9–2.1` 座 | 一次性打穿买堡死锁，存活保城 `99.5%+` |
| **Stage 2B · RL v3** *(`z@@@@@@c` 发布版)* | 混合联赛 + **退火归零 100% 纯稀疏** | **`98W / 2L / 0D` (98.0%)** | **`97.9%`** | **`100.0%`** | `1.13–1.91` 座 | 买堡成为纯胜负内生均衡，400 拍后全胜 |

---

## 二、它是怎么训练出来的

完整方法论、失败排雷与超参细节见 [training/EXPERIMENT_SUMMARY.md](training/EXPERIMENT_SUMMARY.md)，这里给出核心训练路线：

### 1. Stage 1：行为克隆预训练（BC）
- **语料规模与筛选**（筛选脚本见 [training/filter_data.py](training/filter_data.py)，完整 265,338 局 ID 清单见 Release 附件 `bc_corpus_games.json.gz`）：
  - 从 831,341 局官网回放中筛选出 **265,338 局**（`train` 261,338 / `val` 2,000 / `test` 2,000，共 **302,957 个训练视角**，约 1 亿视角帧），在单卡 4090 上以 D4 对称增强流式训练约 2.5 小时。
  - **硬性筛选条件**：
    - 格式版本 `.gior` `v8 ~ v19`（`val`/`test` 严格仅取 `v16/18/19` 对齐最新规则）；标准 1v1 无变体；棋盘 `17~23 × 17~23`；中立城守军 `40~50`；总拍数 `60 ~ 1,500`；排除留出测试集并按轨迹 SHA-256 去重。
    - 经原生引擎逐拍复核，剔除旧先手规则冲突/非法步及终局歧义局，仅保留正常攻王（`capture`）或唯一离开方投降（`resign`）。
    - **三桶合格视角**（目标方未提前离开且非等待步比例 `>= 80%`）：
      - **桶 A（高星胜方，采样权重 ~45%）**：己方星级 `>= 65` 且胜方，排除含 `bot` 字样及已知机器账号；
      - **桶 B（高星败方，采样权重 ~15%）**：己方星级 `>= 70`、败方且局长 `>= 180` 拍，排除机器账号；
      - **桶 C（`Human.exe`，采样权重 ~40%）**：用户名精确匹配 `Human.exe`（不限胜负）。
- **关键工程发现**：推理采用**概率分布采样**远胜贪心解码（贪心极易出现长空过）；流式采样会导致 BC 价值头过拟合，进入 PPO 前必须冻结主干、在与正式训练一致的分布上重新预热 Critic。

### 2. Stage 2A：用“非归零零和势能”打穿买堡死锁
- **为什么直接纯稀疏 RL 学不会买堡？**  
  买一座 45 兵中立城需 150–250 拍才真正回本，前期少 45 兵极易被快攻捅穿。在单卡 1–3 亿帧算力预算下，纯稀疏自博弈会迅速塌缩到“零城快攻”局部均衡；而传统的严格望远镜 PBRS（终局强制 $\phi(s_T)=0$）在 Critic 收敛后会从 TD 误差中被**精确抵消为零**，同样救不了买堡。
- **破局方案**（见 [training/rl/ppo_train_macro.py](training/rl/ppo_train_macro.py)）：
  - **有界非归零零和势能（$M=0.30$）**：非终局步给差分 $w_{\text{aux}}(\phi(s_{t+1})-\phi(s_t))$，终局步只给纯胜负 $\pm 1$ 不再减去 $\phi(s_{T-1})$。中间过程严格抵消（无刷分漏洞），终局真正守住的净城差保留正梯度，且赢棋最低分（`+0.70`）恒远高于输棋最高分（`-0.70`）。
  - **采样与对手池**：废除会定点狙杀 0.3% 稀有买城帧的 `Top-Abs-Adv`，改用 **50% 均匀随机抽样**；保持 256 路并行不断局；引入“胜率 + 买堡数双门禁”的阶梯快攻基线（RL v1）+ 粘性历史 EMA 对手池。

### 3. Stage 2B：撤掉拐杖，100% 纯稀疏胜负定型
- 从 RL v2 权重出发（见 [training/rl/ppo_train_league.py](training/rl/ppo_train_league.py)），组建 **40% 自博弈 + 25% 冻结 RL v1（快攻锚点）+ 20% 冻结 RL v2（经济锚点）+ 15% 动态 EMA 池** 混合联赛。
- 前 50% 训练步将势能权重 $w_{\text{aux}}$ 从 `1.0` 线性平滑退火到 `0.0`，后 50% 连续 **742 轮全程 100% 纯稀疏胜负（$\pm 1$）**。
- 最终模型在无任何辅助奖励下自发维持健康买堡（1.13–1.91 座）并洗掉冗余贪城，对原版 `Human.exe 11.14` 达到 **98.0% 胜率**。

---

## 三、怎么使用与导入

### 0. 下载权重（首次使用）
从本仓库 [Releases (`v1.0.0`)](https://github.com/jcf123456789-web/z-c/releases/tag/v1.0.0) 下载：
- `champion_s2b_it1500_ema.npz`（16.2 MB）→ 放到 `weights/` 目录下；
- *(可选，仅查阅/复现 BC 语料时需要)* `bc_corpus_games.json.gz`（8.67 MB）→ 放到 `training/corpus_meta/` 目录下。

### 1. 安装依赖与离线自检（推荐 Python 3.13）
```bash
pip install -r requirements.txt
python run_ladder.py --self-test
```
首次运行会触发 JAX JIT 编译（约 3 秒），随后打印 `全部通过！单帧稳态耗时=25ms` 即环境就绪。

### 2. 直接作为 Bot 接入 Generals.io 天梯 / 私人房
支持 4 种方式传入 `user_id` 和 `bot_key`（优先级：**命令行 > 环境变量 > `config.json` > 交互输入**）：

- **配置文件**：复制 `config.example.json` 为 `config.json`，填入你的 `user_id`、`bot_key` 与 `username`（`config.json` 已在 `.gitignore` 中）。
- **命令行启动**（Windows 也可直接双击 `start_ladder.bat`）：
```bash
# 1. 打 bot.generals.io 1v1 天梯（循环连打；bot服测试 bot_key 可留空）
python run_ladder.py --user-id "你的ID" --bot-key "你的KEY" --server bot --mode 1v1

# 2. 打正式服 generals.io 1v1 天梯（需要官方发放的 user_id + bot_key）
python run_ladder.py --user-id "你的ID" --bot-key "你的KEY" --server na --mode 1v1

# 3. 进私人房人机测试（加 --once 打完一局自动退出）
python run_ladder.py --user-id "你的ID" --bot-key "你的KEY" --server bot --mode private --room mytest123 --once

# 4. 临时加载其他同架构权重
python run_ladder.py --weights path/to/other_ema.npz
```
> **提示**：国内网络若直连超时，运行前设置 `$env:HTTPS_PROXY="http://127.0.0.1:7897"`（Linux/macOS 用 `export HTTPS_PROXY=...`）即可。默认采用概率采样解码，实战**不要**加 `--greedy`。

### 3. 导入到你自己的项目

#### 方式 A：作为 Python 模块直接导入
把 `gennet/` 和 `weights/` 放入你的工程即可：

```python
from gennet import Agent

# 默认加载 weights/champion_s2b_it1500_ema.npz，也可通过 weights_path 指定自定义权重
bot = Agent(seed=42, greedy=False)
bot.warmup()  # 建议开局前预热一次 JAX JIT

# 按 tick = 0, 1, 2, ... 逐拍传入标准迷雾观测
tiles = [{"visible": False, "type": "fog"} for _ in range(19 * 19)]
for y in range(8, 11):
    for x in range(8, 11):
        tiles[y * 19 + x] = {"visible": True, "type": "land", "owner": -1, "army": 0}
tiles[180] = {"visible": True, "type": "general", "owner": 0, "army": 1}

view = {
    "width": 19,
    "height": 19,
    "player": 0,  # 1v1 座位：0 或 1（建议保留真实座位以对齐先手奇偶特征）
    "tick": 0,
    "tiles": tiles,
    "scores": [
        {"player": 0, "army": 1, "land": 1},
        {"player": 1, "army": 1, "land": 1},
    ],
}

action = bot.decide(view)
# 返回 {"kind": "wait"} 或 {"kind": "move", "from": 180, "to": 181, "half": False}

# 开始新局时重置内部记忆
bot.reset(seed=43)
```

- `tiles` 按行优先排列，长度 `width × height`（棋盘宽高上限各 24）。可见格 `type` 取 `land` / `general` / `city` / `mountain`，`owner` 取 `0` / `1` / `-1`（中立）；隐藏格 `visible=False`，`type` 取 `fog` 或 `obstacle`。
- 格子编号 `idx = row * width + col`；`half=True` 表示分半出兵，否则留 1 兵全出。

#### 方式 B：作为跨语言子进程调用（stdin / stdout JSONL）
适合 Node.js、C++、Rust 等客户端直接对接：
```bash
python -m gennet --seed 42
```
每行向 stdin 发送一份与上面 `view` 相同的 JSON，程序从 stdout 返回一行动作 JSON；开新局先发送 `{"reset": true}`，程序回复 `{"ready": true}`。

### 4. 复现训练与强化学习微调
- **继续跑纯稀疏强化学习（无需 BC 语料）**：在 Linux + CUDA 12 GPU 环境下安装 `training/requirements-cuda.txt`，参考 `training/rl/start_rl04_stage2b.sh` 或 `training/rl/start_rl05_apex.sh`，以 `champion_s2b_it1500_ema.npz` 为起点直接开训。
- **从零重训 BC**：根据 `training/corpus_meta/bc_corpus_games.json.gz` 与 `training/filter_data.py` 准备 `training/corpus/data.bin` 和 `index.tsv`，按 [training/START.md](training/START.md) 执行 `bash run4090.sh pilot` / `resume`。

---

## 目录结构与协议

```text
.
├── run_ladder.py                 # 官方天梯 / 私人房独立客户端
├── start_ladder.bat              # Windows 一键启动脚本
├── config.example.json           # 账号配置模板
├── requirements.txt              # 推理与联网依赖
├── gennet/                       # z@@@@@@c 推理核心（Agent + stdin/stdout 接口）
├── weights/                      # 放置从 Release 下载的 champion_s2b_it1500_ema.npz
├── training/                     # 完整 BC + RL 训练源码、JAX 轻量引擎、冒烟图与实验报告
│   ├── rl/                       # Stage 2A 势能训练 & Stage 2B/2C 纯稀疏联赛脚本
│   ├── engine/                   # 轻量 JAX Generals.io 环境引擎
│   ├── corpus_meta/              # 筛选统计、零泄漏校验与（从 Release 下载的）对局清单
│   └── EXPERIMENT_SUMMARY.md     # 完整四代实验方法论与战绩复盘
├── LICENSE                       # MIT License
└── LICENSE-engine.txt            # 底层轻量引擎沿用的上游开源协议
```
