#!/bin/bash
# Aktivace prostředí
source vllm_venv/bin/activate

# Zajistí, že ID karet odpovídají tomu, co vidíš v nvidia-smi
export FLASHINFER_DISABLE_VERSION_CHECK=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1

# Spuštění vLLM serveru
python -m vllm.entrypoints.openai.api_server \
    --model ./model-gguf/SiriusAI-Text2SQL-32B-v3.Q4_K_M.gguf \
    --tokenizer Qwen/Qwen2.5-Coder-32B-Instruct \
    --quantization gguf \
    --gpu-memory-utilization 0.9 \
    --max-model-len 4096 \
    --max-num-seqs 32 \
    --enforce-eager \
    --max-logprobs 5 \
    --port 9876
