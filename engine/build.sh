#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/build/engine"
clang++ -std=c++20 -O3 -arch arm64 \
  -fobjc-arc -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_gguf.cpp" \
  "$ROOT/engine/src/md_metal.mm" \
  "$ROOT/engine/src/md_bench.cpp" \
  -framework Metal -framework Foundation \
  -o "$ROOT/build/engine/md_bench"

clang++ -std=c++20 -O3 -arch arm64 \
  -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_gguf.cpp" \
  "$ROOT/engine/src/md_inspect.cpp" \
  -o "$ROOT/build/engine/md_inspect"

clang++ -std=c++20 -O3 -arch arm64 -march=armv8-a+crypto \
  -fobjc-arc -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_flash_kv.mm" \
  "$ROOT/engine/src/md_flash_kv_test.cpp" \
  -framework Metal -framework Foundation -framework Security \
  -o "$ROOT/build/engine/md_flash_kv_test"

clang++ -std=c++20 -O3 -arch arm64 -march=armv8-a+crypto \
  -fobjc-arc -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_gguf.cpp" \
  "$ROOT/engine/src/md_tokenizer.cpp" \
  "$ROOT/engine/src/md_expert.mm" \
  "$ROOT/engine/src/md_flash_kv.mm" \
  "$ROOT/engine/src/md_llm.mm" \
  "$ROOT/engine/src/md_run.cpp" \
  -framework Metal -framework Foundation -framework Security \
  -o "$ROOT/build/engine/md_run"

clang++ -std=c++20 -O3 -arch arm64 -march=armv8-a+crypto \
  -fobjc-arc -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_gguf.cpp" \
  "$ROOT/engine/src/md_tokenizer.cpp" \
  "$ROOT/engine/src/md_expert.mm" \
  "$ROOT/engine/src/md_flash_kv.mm" \
  "$ROOT/engine/src/md_embed.mm" \
  "$ROOT/engine/src/md_llm.mm" \
  "$ROOT/engine/src/md_llm_test.cpp" \
  -framework Metal -framework Foundation -framework Security \
  -o "$ROOT/build/engine/md_llm_test"

clang++ -std=c++20 -O3 -arch arm64 \
  -fobjc-arc -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_gguf.cpp" \
  "$ROOT/engine/src/md_dflash2.mm" \
  "$ROOT/engine/src/md_dflash2_test.cpp" \
  -framework Metal -framework Foundation \
  -o "$ROOT/build/engine/md_dflash2_test"

clang++ -std=c++20 -O3 -arch arm64 \
  -fobjc-arc -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_gguf.cpp" \
  "$ROOT/engine/src/md_expert.mm" \
  "$ROOT/engine/src/md_prune_main.cpp" \
  -framework Metal -framework Foundation \
  -o "$ROOT/build/engine/md_prune"

clang++ -std=c++20 -O3 -arch arm64 \
  -fobjc-arc -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_gguf.cpp" \
  "$ROOT/engine/src/md_expert.mm" \
  "$ROOT/engine/src/md_expert_test.cpp" \
  -framework Metal -framework Foundation \
  -o "$ROOT/build/engine/md_expert_test"

clang++ -std=c++20 -O3 -arch arm64 -march=armv8-a+crypto \
  -fobjc-arc -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_gguf.cpp" \
  "$ROOT/engine/src/md_tokenizer.cpp" \
  "$ROOT/engine/src/md_expert.mm" \
  "$ROOT/engine/src/md_flash_kv.mm" \
  "$ROOT/engine/src/md_dflash2.mm" \
  "$ROOT/engine/src/md_qwen4.mm" \
  "$ROOT/engine/src/md_qwen4_run.cpp" \
  -framework Metal -framework Foundation -framework Security \
  -o "$ROOT/build/engine/md_qwen4_run"

clang++ -std=c++20 -O3 -arch arm64 -march=armv8-a+crypto \
  -fobjc-arc -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_gguf.cpp" \
  "$ROOT/engine/src/md_tokenizer.cpp" \
  "$ROOT/engine/src/md_expert.mm" \
  "$ROOT/engine/src/md_flash_kv.mm" \
  "$ROOT/engine/src/md_embed.mm" \
  "$ROOT/engine/src/md_llm.mm" \
  "$ROOT/engine/src/md_dflash2.mm" \
  "$ROOT/engine/src/md_qwen4.mm" \
  "$ROOT/engine/src/md_vision.mm" \
  "$ROOT/engine/src/md_serve.mm" \
  "$ROOT/engine/src/md_serve_main.cpp" \
  -framework Metal -framework Foundation -framework Security \
  -framework CoreGraphics -framework ImageIO -framework Accelerate \
  -o "$ROOT/build/engine/md_serve"

clang++ -std=c++20 -O3 -arch arm64 -march=armv8-a+crypto \
  -fobjc-arc -Wall -Wextra \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_gguf.cpp" \
  "$ROOT/engine/src/md_vision.mm" \
  "$ROOT/engine/src/md_vision_test.cpp" \
  -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -framework Accelerate \
  -o "$ROOT/build/engine/md_vision_test"

clang++ -std=c++20 -O3 -arch arm64 \
  -fobjc-arc -Wall -Wextra \
  -DMD_SERVE_MOCK_ONLY \
  -I"$ROOT/engine/include" \
  "$ROOT/engine/src/md_serve.mm" \
  "$ROOT/engine/src/md_serve_test.cpp" \
  -framework Foundation \
  -o "$ROOT/build/engine/md_serve_test"

echo "Built: $ROOT/build/engine/{md_bench,md_inspect,md_flash_kv_test,md_run,md_llm_test,md_dflash2_test,md_prune,md_expert_test,md_qwen4_run,md_serve,md_vision_test,md_serve_test}"
