#!/bin/sh
# Downloads the MNIST test set (idx format) into
# $ZEOLITE_MNIST_DIR (default ~/.cache/zeolite/mnist) — the images the
# `zeolite compile --exec --image <n>` real-image gate feeds through the
# full model. 10k images + labels, ~1.7 MB.
#
# Mirrors (in order): the PyTorch ossci-datasets S3 mirror, the classic
# Yann LeCun site. The files are the original idx-format MNIST test set
# (t10k-images magic 2051, t10k-labels magic 2049, big-endian counts).
set -e

DIR="${ZEOLITE_MNIST_DIR:-$HOME/.cache/zeolite/mnist}"
mkdir -p "$DIR"

fetch_gunzip() {
    dst="$1"; url_primary="$2"; url_fallback="$3"
    if [ -f "$dst" ]; then
        echo "$dst already present"
        return 0
    fi
    echo "fetching $url_primary"
    if ! curl -fsSL --retry 2 -o "$dst.gz" "$url_primary"; then
        echo "  primary mirror failed, trying $url_fallback"
        curl -fsSL --retry 2 -o "$dst.gz" "$url_fallback"
    fi
    gunzip -f "$dst.gz"
}

fetch_gunzip "$DIR/t10k-images-idx3-ubyte" \
    "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz" \
    "https://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz"
fetch_gunzip "$DIR/t10k-labels-idx1-ubyte" \
    "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz" \
    "https://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz"

# Structural check: magic + element count (python3 is in the repo's
# toolchain — the extraction scripts use it).
python3 - "$DIR" <<'EOF'
import struct, sys
d = sys.argv[1]
img = open(f"{d}/t10k-images-idx3-ubyte", "rb").read()
lbl = open(f"{d}/t10k-labels-idx1-ubyte", "rb").read()
assert struct.unpack(">I", img[:4])[0] == 2051, "images magic"
n, r, c = struct.unpack(">III", img[4:16])
assert struct.unpack(">I", lbl[:4])[0] == 2049, "labels magic"
ln = struct.unpack(">I", lbl[4:8])[0]
assert len(img) == 16 + n * r * c, "images truncated"
assert ln == n, "label count"
assert all(b < 10 for b in lbl[8:]), "label range"
print(f"MNIST test set OK: {n} images {r}x{c}, {ln} labels")
EOF
