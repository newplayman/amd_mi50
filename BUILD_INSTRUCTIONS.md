# llama.cpp HIP 编译与部署指南

## 环境要求
- Ubuntu 24.04
- ROCm 6.4.3
- AMD MI50 (gfx906)

## 编译步骤

### 1. 安装依赖
```bash
sudo apt install -y cmake build-essential git
sudo apt install -y rocblas rocprim roctracer-dev rocm-libs
```

### 2. 克隆源码
```bash
cd /home/d3/src
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-master
```

### 3. HIP 编译
```bash
cd llama.cpp-master
mkdir build-hip-q35 && cd build-hip-q35

cmake \
  -DGGML_HIP=ON \
  -DROCM_ROOT=/opt/rocm-6.4.3 \
  -DGPU_TARGETS="gfx906" \
  -DGGML_FLASH_ATTN=ON \
  -DGGML_BLAS=ON \
  -DBLAS_VENDOR=ROCK \
  ..

make -j$(nproc)
```

### 4. 验证编译
```bash
./bin/llama-server --version
```

## ROCm 配置

### 环境变量
```bash
export LD_LIBRARY_PATH=/opt/rocm-6.4.3/lib:/opt/rocm-6.4.3/llvm/lib:$LD_LIBRARY_PATH
export HSA_OVERRIDE_GFX_VERSION=9.0.6
export HIP_VISIBLE_DEVICES=0,1
export ROCBLAS_TENSILE_LIBPATH=/opt/rocm-6.4.3/lib/rocblas/library
```

### rocBLAS 安装
```bash
# 如缺少特定版本
sudo dpkg -i /root/rocblas-check/rocblas_4.3.0.60304-76~24.04_amd64.deb
```

## 模型格式转换

### GGUF 格式
```bash
# 使用 llama.cpp 转换工具
python3 convert_hf_to_gguf.py \
  --model <huggingface_model> \
  --outfile model.gguf \
  --outtype f16
```

### 量化
```bash
./quantize model.gguf model-q4_k_m.gguf q4_k_m
./quantize model.gguf model-q8_0.gguf q8_0
```

## 运行参数

### 双 GPU 配置
```bash
./llama-server \
  -m model.gguf \
  --device ROCm0,ROCm1 \
  --split-mode layer \
  --tensor-split 50,50 \
  --n-gpu-layers 99 \
  --ctx-size 32768 \
  --threads 16 \
  --batch-size 512 \
  --ubatch-size 256 \
  --flash-attn on \
  -ctk q8_0 -ctv q8_0
```

### 参数说明
- `--split-mode layer`: 按层分配 GPU
- `--tensor-split 50,50`: 每 GPU 50% 张量
- `-ctk/-ctv`: KV 缓存量化
- `--flash-attn`: Flash Attention 2

## 常见问题

### 1. 编译错误
```bash
# 确保 ROCm 路径正确
cmake -DROCM_ROOT=/opt/rocm-6.4.3 ...
```

### 2. GPU 未识别
```bash
# 检查设备
/opt/rocm-6.4.3/bin/rocm-smi

# 检查环境变量
echo $HIP_VISIBLE_DEVICES
```

### 3. 内存不足
```bash
# 减小 batch 和 ubatch
-b 256 -ub 128
```

---
版本：1.0
