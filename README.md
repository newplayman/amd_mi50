# AMD MI50 本地大模型部署方案

## 硬件配置
- **GPU**: 2x AMD Radeon Instinct MI50 32GB (gfx906)
- **CPU**: 24 线程
- **系统**: Ubuntu 24.04 + ROCm 6.4.3

## 软件栈
- **llama.cpp**: HIP 编译版本，支持 ROCm GPU 加速
- **vLLM**: gfx906 优化版本
- **OpenWebUI**: Web 界面
- **LXC**: 容器隔离

## 模型列表

### 已部署模型
| 模型 | 类型 | 量化 | 上下文 | 端口 |
|------|------|------|--------|------|
| Qwen35-35B-A3B | 混合专家 | Q8_0 | 262K | 18089 |
| Qwopus3.5-27B | Dense | Q8_0 | 64K | 18080 |
| Qwen3-32B-AWQ | Dense | AWQ | 32K | 18088 |
| Qwen3-Coder-Next | - | Q4_K_M | 131K | 18080 |

## 架构说明

```
┌─────────────────────────────────────────────────────────────┐
│                    用户层                                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────────────┐   │
│  │OpenWebUI │  │Claude Code│  │ 第三方应用               │   │
│  │ :3000    │  │ :18111   │  │                          │   │
│  └────┬─────┘  └────┬─────┘  └──────────┬───────────────┘   │
│       │             │                    │                   │
└───────┼─────────────┼────────────────────┼───────────────────┘
        │             │                    │
┌───────┴─────────────┴────────────────────┴───────────────────┐
│                    代理层                                     │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Anthropic Bridge (18111) → OpenAI API (18080/18089)   │  │
│  │  OpenAI Compat Proxy (18084) → Backend (18083)          │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
        │
┌───────┴──────────────────────────────────────────────────────┐
│                    推理层 (LXC: rocm-llama)                   │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  llama-server (HIP 编译)                               │  │
│  │  - 双 GPU 分层并行 (split-mode layer)                  │  │
│  │  - Flash Attention 2                                   │  │
│  │  - ROCm0, ROCm1 设备映射                               │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
        │
┌───────┴──────────────────────────────────────────────────────┐
│                    存储层                                     │
│  /mnt/ai_models/ (NFS 挂载)                                  │
│  - Qwen35_35B_A3B_FP8-256x2.6B-Q8_0.gguf (45GB)             │
│  - Qwopus3.5-27B-v3-Q8_0.gguf (27GB)                        │
│  - Qwen3-32B-AWQ (模型目录)                                 │
└──────────────────────────────────────────────────────────────┘
```

## 主要脚本

### 启动脚本
- `llama-binaries/start_qwen3_rocm_256k.sh` - 启动 256K 上下文模型
- `llama-binaries/start_qwen3_rocm_fast.sh` - 快速启动脚本
- `ai_models/start_qwen35_35b_a3b.sh` - 启动 Qwen35-35B
- `ai_models/start_qwen35_256k.sh` - 启动 256K 版本

### 管理脚本
- `llama-binaries/stop_qwen3_rocm_256k.sh` - 停止服务
- `llama-binaries/status_qwen3_rocm_256k.sh` - 查看状态
- `llama-binaries/watchdog_qwen3_rocm.sh` - 自动监控和恢复

### 代理脚本
- `llama-binaries/anthropic_openai_bridge.py` - Anthropic → OpenAI 桥接
- `claude-proxy.py` - Claude Code 代理

## 端口映射
| 端口 | 服务 | 说明 |
|------|------|------|
| 18080 | llama-server | Qwopus3.5-27B |
| 18089 | llama-server | Qwen35-35B-A3B |
| 18088 | vLLM | Qwen3-32B-AWQ |
| 18084 | OpenAI Compat Proxy | 兼容代理 |
| 18111 | Anthropic Bridge | Claude API |
| 3000 | OpenWebUI | Web UI |

## 编译说明

### llama.cpp HIP 编译
```bash
cd /home/d3/src/llama.cpp-master
mkdir build-hip-q35 && cd build-hip-q35
cmake -DGGML_HIP=ON \
      -DROCM_ROOT=/opt/rocm-6.4.3 \
      -DGPU_TARGETS="gfx906" \
      -DGGML_FLASH_ATTN=ON \
      ..
make -j$(nproc)
```

### 依赖项
- ROCm 6.4.3
- rocBLAS 4.3.0.60304
- Tensile GPU 库

## 性能指标
- **Qwen35-35B-A3B**: ~30-40 tok/s (双 MI50)
- **Qwopus3.5-27B**: ~35-45 tok/s (双 MI50)
- **Qwen3-32B-AWQ**: ~30-34 tok/s (vLLM)

## 安全注意
- 默认监听 `0.0.0.0`，如需仅本地访问，修改 `--host 127.0.0.1`
- API 密钥配置在环境变量中
- 建议使用 SSH 隧道进行远程访问

## 故障排除
```bash
# 查看服务状态
llama-binaries/status_qwen3_rocm_256k.sh

# 查看日志
lxc exec rocm-llama -- tail -f /root/qwen3_server_rocm.log

# 手动重启
llama-binaries/stop_qwen3_rocm_256k.sh
llama-binaries/start_qwen3_rocm_256k.sh
```

---
版本：1.0
最后更新：2026-04-16
