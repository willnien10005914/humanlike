#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

# ffmpeg decodes YouTube audio. bzip2 unpacks the speech models.
packages=(python3 python3-venv python3-pip curl ca-certificates tar bzip2 ffmpeg)
missing=()
for package in "${packages[@]}"; do
    dpkg-query -W -f '${Status}' "$package" 2>/dev/null | grep -q 'install ok installed' || missing+=("$package")
done
if ((${#missing[@]})); then
    if [[ ${EUID:-$(id -u)} -eq 0 ]]; then
        apt-get update
        DEBIAN_FRONTEND=noninteractive apt-get install -y "${missing[@]}"
    else
        sudo apt-get update
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "${missing[@]}"
    fi
fi

mkdir -p .runtime models
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
command -v ffmpeg >/dev/null
.venv/bin/yt-dlp --version >/dev/null

download() {
    local url="$1" file="$2"
    if [[ ! -s "$file" ]]; then
        curl --fail --location --silent --show-error --retry 2 -o "$file.part" "$url"
        mv -- "$file.part" "$file"
    fi
}

release=https://github.com/k2-fsa/sherpa-onnx/releases/download
asr=sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
tts=kokoro-multi-lang-v1_1
yue=vits-cantonese-hf-xiaomaiiwn
nan=vits-mms-nan
if [[ ! -s models/$yue/$yue.onnx || ! -s models/$yue/rule.fst ]]; then
    download "$release/tts-models/$yue.tar.bz2" "models/$yue.tar.bz2"
    tar -xjf "models/$yue.tar.bz2" -C models
fi
if [[ ! -s models/$nan/model.onnx || ! -s models/$nan/tokens.txt ]]; then
    download "$release/tts-models/$nan.tar.bz2" "models/$nan.tar.bz2"
    tar -xjf "models/$nan.tar.bz2" -C models
fi
llm=qwen2.5-1.5b-instruct-q4_k_m.gguf
download "$release/asr-models/silero_vad.onnx" models/silero_vad.onnx
mkdir -p models/speaker
download "$release/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx" \
    models/speaker/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
for spec in "asr-models/$asr" "tts-models/$tts"; do
    name=${spec#*/}
    if [[ ! -s "models/$name/tokens.txt" || ! -s "models/$name/$(if [[ $name == "$asr" ]]; then printf model.int8.onnx; else printf model.onnx; fi)" ]]; then
        download "$release/$spec.tar.bz2" "models/$name.tar.bz2"
        tar -xjf "models/$name.tar.bz2" -C models
    fi
done
download "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/$llm?download=true" "models/$llm"

dir=.runtime/llama-vulkan
tag=b13170
archive=llama-$tag-bin-ubuntu-vulkan-arm64.tar.gz
mkdir -p "$dir"
if [[ ! -x "$dir/llama-$tag/llama-server" ]]; then
    download "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$archive" "$dir/$archive"
    printf '%s  %s\n' 38b441baba4ec787ed8f261639c0ae6953eed89401763b88d9cefbf97dd4ca67 "$dir/$archive" | sha256sum --check
    tar -xzf "$dir/$archive" -C "$dir"
fi
"$dir/llama-$tag/llama-server" --list-devices
.venv/bin/python offline_pack.py
printf 'Run bash deploy-services.sh to start the local services, then bash pinggy.sh for HTTPS.\n'
