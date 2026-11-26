#!/usr/bin/env bash
# Build pure MUSA C++ fused ops (hfit_mp31_ops.so) for MTT S5000 (MP31) inside the vLLM-MUSA container.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-$HERE/hfit_mp31_ops.so}"
TMP_OBJ="/tmp/hfit_mp31_kernels_prod.o"
PY_INC="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')"
TORCH_DIR="$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
TORCH_MUSA_DIR="$(python3 -c 'import torch_musa, os; print(os.path.dirname(torch_musa.__file__))')"

/usr/local/musa/bin/mcc --offload-arch=mp_31 -O3 -std=c++17 \
  -fmusa-flush-denormals-to-zero -fPIC -c \
  "$HERE/hfit_mp31_kernels_prod.mu" -o "$TMP_OBJ"

g++ -O3 -std=c++17 -shared -fPIC \
  "$HERE/hfit_mp31_ext_prod.cpp" "$TMP_OBJ" \
  -I"$PY_INC" \
  -I"$TORCH_DIR/include" \
  -I"$TORCH_DIR/include/torch/csrc/api/include" \
  -I"$TORCH_MUSA_DIR/share/torch_musa_codegen" \
  -I"$TORCH_MUSA_DIR/.." \
  -I/usr/local/musa/include \
  -L"$TORCH_DIR/lib" -L"$TORCH_MUSA_DIR/lib" -L/usr/local/musa/lib \
  -ltorch -ltorch_cpu -ltorch_python -lc10 -lmusa_python -lmusart \
  -Wl,-rpath,"$TORCH_DIR/lib" -Wl,-rpath,"$TORCH_MUSA_DIR/lib" -Wl,-rpath,/usr/local/musa/lib \
  -o "$OUT"

rm -f "$TMP_OBJ"
echo "Built $OUT"
