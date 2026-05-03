#!/bin/bash
# Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

# File:           XiYan_start_server.sh
# Author:         Jakub Lůčný (Brno University of Technology, FIT)
# Date:           3.5.2026
# Description:    Script used to run the local vLLM server with XiYan-SQL model.

source vllm_venv/bin/activate

# Make sure that ID of GPUs is as expected
export FLASHINFER_DISABLE_VERSION_CHECK=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1

# Run vLLM server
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
