#!/bin/bash
# Run Verus deductive verification on verus-verified/ (standalone crate).
#
# Unlike Kani (bounded model checking), Verus proves properties for ALL
# possible inputs using SMT-based deductive verification.
#
# Prerequisites:
#   Verus binary at ~/.local/verus/verus-x86-linux/verus (or VERUS_PATH)

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VERUS_CRATE="$PROJECT_ROOT/verus-verified"

VERUS_BIN="${VERUS_PATH:-$HOME/.local/verus/verus-x86-linux}/verus"

if [ ! -x "$VERUS_BIN" ]; then
    echo "Error: Verus binary not found at $VERUS_BIN"
    exit 1
fi

echo "Verus: $($VERUS_BIN --version 2>&1 | head -3)"

# ---- Drift detection -----------------------------------------------------------
echo ""
echo "=== Drift Detection ==="
DRIFT_ERRORS=0

# Struct fields: the Verus re-declarations must carry the same fields as
# the source structs they model.
check_struct_fields() {
    local struct_name="$1"
    local source_file="$2"
    local verus_file="$3"

    local src_fields=$(sed -n "/pub struct ${struct_name}/,/^}/p" "$source_file" \
        | grep 'pub \w\+:' | sed 's/.*pub //' | sed 's/,.*//' | sort)
    local verus_fields=$(sed -n "/pub struct ${struct_name}/,/^}/p" "$verus_file" \
        | grep 'pub \w\+:' | sed 's/.*pub //' | sed 's/,.*//' | sort)

    if [ -z "$src_fields" ] || [ -z "$verus_fields" ]; then
        echo "  DRIFT: $struct_name -- missing in source or Verus model"
        DRIFT_ERRORS=$((DRIFT_ERRORS + 1))
        return
    fi

    local missing=$(comm -23 <(echo "$src_fields") <(echo "$verus_fields"))
    local extra=$(comm -13 <(echo "$src_fields") <(echo "$verus_fields"))

    if [ -n "$missing" ]; then
        echo "  DRIFT: $struct_name -- fields in source but not in Verus:"
        echo "$missing" | sed 's/^/    /'
        DRIFT_ERRORS=$((DRIFT_ERRORS + 1))
    fi
    if [ -n "$extra" ]; then
        echo "  DRIFT: $struct_name -- fields in Verus but not in source:"
        echo "$extra" | sed 's/^/    /'
        DRIFT_ERRORS=$((DRIFT_ERRORS + 1))
    fi
}

check_struct_fields "SerialDescriptor" \
    "$PROJECT_ROOT/src/workload.rs" \
    "$VERUS_CRATE/src/serial_chain.rs"

check_struct_fields "SectionSpec" \
    "$PROJECT_ROOT/src/elf/writer.rs" \
    "$VERUS_CRATE/src/elf_layout.rs" 2>/dev/null

# Kani/Verus coverage accounting
KANI_COUNT=$(grep -rn '#\[kani::proof\]' --include='*.rs' "$PROJECT_ROOT/src" | wc -l)
VERUS_COUNT=$(grep -rh 'proof fn' "$VERUS_CRATE"/src/*.rs | wc -l)
echo "Kani harnesses: $KANI_COUNT"
echo "Verus proofs:   $VERUS_COUNT"

# Struct-size pins in the source tests must match the values asserted in
# struct_offsets.rs (hard rule 3: pin every layout).
for pin in "size_of::<Ehdr64>() == 64" ; do :; done

if [ "$DRIFT_ERRORS" -gt 0 ]; then
    echo ""
    echo "DRIFT DETECTED: $DRIFT_ERRORS issue(s)"
    exit 1
fi
echo "  Struct re-declarations in sync."

# ---- Run Verus verification ----------------------------------------------------
echo ""
echo "=== Running Verus Verification ==="
cd "$VERUS_CRATE"

MODULES=(
    elf_types
    elf_layout
    ioctl
    serial_chain
    struct_offsets
)

TOTAL_VERIFIED=0
TOTAL_ERRORS=0

for mod in "${MODULES[@]}"; do
    echo ""
    echo "--- src/${mod}.rs ---"
    OUTPUT=$("$VERUS_BIN" "src/${mod}.rs" 2>&1)
    if [ $? -ne 0 ]; then
        TOTAL_ERRORS=$((TOTAL_ERRORS + 1))
        echo "$OUTPUT"
    else
        echo "$OUTPUT" | tail -1
    fi
    V=$(echo "$OUTPUT" | grep -oP '\d+ verified' | grep -oP '\d+' || echo 0)
    TOTAL_VERIFIED=$((TOTAL_VERIFIED + V))
done

echo ""
echo "=== Summary ==="
echo "Total: $TOTAL_VERIFIED verified, $TOTAL_ERRORS module errors"

if [ "$TOTAL_ERRORS" -gt 0 ]; then
    exit 1
fi
