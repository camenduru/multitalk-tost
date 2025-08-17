FROM ubuntu:22.04

WORKDIR /content

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=True
ENV PYTHONDONTWRITEBYTECODE=True
ENV PATH="/home/camenduru/.local/bin:/usr/local/cuda/bin:${PATH}"

RUN apt update -y && apt install -y software-properties-common build-essential \
    libegl1 libgl1 libglib2.0-0 zlib1g-dev libncurses5-dev libgdbm-dev libnss3-dev libssl-dev libreadline-dev libffi-dev cmake && \
    add-apt-repository -y ppa:git-core/ppa && apt update -y && \
    apt install -y python-is-python3 python3-pip sudo nano aria2 curl wget git git-lfs unzip unrar ffmpeg xvfb && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://developer.download.nvidia.com/compute/cuda/12.9.1/local_installers/cuda_12.9.1_575.57.08_linux.run -d /content -o cuda_12.9.1_575.57.08_linux.run && sh cuda_12.9.1_575.57.08_linux.run --silent --toolkit && \
    echo "/usr/local/cuda/lib64" >> /etc/ld.so.conf && ldconfig && \
    git clone https://github.com/aristocratos/btop /content/btop && cd /content/btop && make && make install && \
    git clone https://github.com/google/draco /content/draco && \
    cd /content/draco && mkdir build && cd /content/draco/build && cmake .. && make && make install && \
    adduser --disabled-password --gecos '' camenduru && \
    adduser camenduru sudo && \
    echo '%sudo ALL=(ALL) NOPASSWD:ALL' >> /etc/sudoers && \
    chown -R camenduru:camenduru /content && \
    chmod -R 777 /content && \
    chown -R camenduru:camenduru /home && \
    chmod -R 777 /home
    
USER camenduru

RUN pip install --no-cache-dir torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu129 && \
    pip install --no-cache-dir xformers --extra-index-url https://download.pytorch.org/whl/cu129 && \
    pip install --no-cache-dir https://github.com/camenduru/wheels/releases/download/3090/flash_attn-2.8.0.post2-cp310-cp310-linux_x86_64.whl --no-build-isolation && \
    pip install --no-cache-dir easydict git+https://github.com/huggingface/diffusers xfuser imageio imageio-ffmpeg soundfile scikit-image ftfy loguru attr num2words spacy phonemizer-fork espeakng_loader imageio imageio-ffmpeg gradio boto3 runpod && \
    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch main https://github.com/MeiGen-AI/MultiTalk /content/MultiTalk && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/MeiGen-AI/MeiGen-MultiTalk/resolve/main/quant_models/quant_model_int8_FusionX.safetensors -d /content/MultiTalk/weights/MeiGen-MultiTalk/quant_models -o quant_model_int8_FusionX.safetensors && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/MeiGen-AI/MeiGen-MultiTalk/raw/main/quant_models/quantization_map_int8_FusionX.json -d /content/MultiTalk/weights/MeiGen-MultiTalk/quant_models -o quantization_map_int8_FusionX.json && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/MeiGen-AI/MeiGen-MultiTalk/resolve/main/quant_models/t5_int8.safetensors -d /content/MultiTalk/weights/MeiGen-MultiTalk/quant_models -o t5_int8.safetensors && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/MeiGen-AI/MeiGen-MultiTalk/raw/main/quant_models/t5_map_int8.json -d /content/MultiTalk/weights/MeiGen-MultiTalk/quant_models -o t5_map_int8.json && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/TencentGameMate/chinese-wav2vec2-base/resolve/main/pytorch_model.bin -d /content/MultiTalk/weights/chinese-wav2vec2-base -o pytorch_model.bin && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/TencentGameMate/chinese-wav2vec2-base/raw/main/preprocessor_config.json -d /content/MultiTalk/weights/chinese-wav2vec2-base -o preprocessor_config.json && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/raw/main/google/umt5-xxl/special_tokens_map.json -d /content/MultiTalk/weights/Wan2.1-I2V-14B-480P/google/umt5-xxl -o special_tokens_map.json && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/resolve/main/google/umt5-xxl/spiece.model -d /content/MultiTalk/weights/Wan2.1-I2V-14B-480P/google/umt5-xxl -o spiece.model && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/resolve/main/google/umt5-xxl/tokenizer.json -d /content/MultiTalk/weights/Wan2.1-I2V-14B-480P/google/umt5-xxl -o tokenizer.json && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/raw/main/google/umt5-xxl/tokenizer_config.json -d /content/MultiTalk/weights/Wan2.1-I2V-14B-480P/google/umt5-xxl -o tokenizer_config.json && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/resolve/main/xlm-roberta-large/sentencepiece.bpe.model -d /content/MultiTalk/weights/Wan2.1-I2V-14B-480P/xlm-roberta-large -o sentencepiece.bpe.model && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/raw/main/xlm-roberta-large/special_tokens_map.json -d /content/MultiTalk/weights/Wan2.1-I2V-14B-480P/xlm-roberta-large -o special_tokens_map.json && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/resolve/main/xlm-roberta-large/tokenizer.json -d /content/MultiTalk/weights/Wan2.1-I2V-14B-480P/xlm-roberta-large -o tokenizer.json && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/raw/main/xlm-roberta-large/tokenizer_config.json -d /content/MultiTalk/weights/Wan2.1-I2V-14B-480P/xlm-roberta-large -o tokenizer_config.json && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/resolve/main/Wan2.1_VAE.pth -d /content/MultiTalk/weights/Wan2.1-I2V-14B-480P -o Wan2.1_VAE.pth && \
    aria2c --console-log-level=error -c -x 16 -s 16 -k 1M https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/resolve/main/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth -d /content/MultiTalk/weights/Wan2.1-I2V-14B-480P -o models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth

COPY ./gradio.py /content/MultiTalk/gradio.py
WORKDIR /content/MultiTalk
CMD python gradio.py