#!/bin/bash
#SBATCH --job-name=mast3r-infer-pt
#SBATCH --nodelist=kasailab-node03
#SBATCH --output=logs/inference_pytorch_%j.out
#SBATCH --error=logs/inference_pytorch_%j.err

set -e

cd /exps/umemura/mast3r

# 一時的なPython設定ファイルを作成
tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/mast3r-pytorch-rope.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT

cat > "$tmpdir/sitecustomize.py" <<'PY'
import builtins

_original_import = builtins.__import__

def _import_without_curope(name, globals=None, locals=None,
                           fromlist=(), level=0):
    if name == "models.curope":
        print(
            "[RoPE2D test] Blocking CUDA extension import. "
            "Using PyTorch fallback.",
            flush=True
        )
        raise ImportError("Forced PyTorch RoPE2D fallback")

    return _original_import(name, globals, locals, fromlist, level)

builtins.__import__ = _import_without_curope

print("[RoPE2D test] sitecustomize loaded.", flush=True)
PY

# Python起動時に上記設定を読み込ませる
export PYTHONPATH="$tmpdir${PYTHONPATH:+:$PYTHONPATH}"

# 既存の推論スクリプトをそのまま実行
bash ./test_inference.sh
