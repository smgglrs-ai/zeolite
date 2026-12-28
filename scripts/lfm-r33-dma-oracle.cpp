// lfm-r33-dma-oracle.cpp — THE GETDMACOST HARNESS (LFM round 33).
//
// The honest oracle for the seven unpinned spill-candidate prices: the
// reference's OWN VPUNN library (thirdparty/vpucostmodel @ the pinned
// checkout, the SAME static libs libopenvino_intel_npu_compiler.so was
// linked from) + the reference's OWN embedded NPU40XX model data
// (COST_MODEL_4_0, cost_model_data_4_0.hpp.inc @ the reference build
// tree). It replicates the spilledOperationCycleCost query chain 1:1:
//
//   spilledOperationCycleCost (feasible_memory_scheduler.cpp:430-460)
//     -> E#228695: non-multi-cluster buffers price CMX_TO_CMX
//     -> getDMACost(buffer, NPU40XX, VPU_4_0, model, ports, dir)
//        (dma_cost_model_utils.cpp:970-976)
//     -> selectValueDMACost -> contiguous path (NPU40XX is not
//        stride-aware: usesStrideAwareDMACostModel == false)
//     -> costModel->DMA(vpuDevice, {tensor}, {tensor}, CMX, CMX)
//        (dma_cost_model_utils.cpp:681-684)
//
// The VPUNN tensor form is getVPUNNTensor (cost_model_utils.cpp:38-48):
// rank>=4 -> {W,H,C,N} over the LAST FOUR dims (a 5th dim drops,
// E#160854/E#217862); smaller -> {totalSize,1,1,1}. The element type is
// getVPUNNWorkloadElementType (cost_model.cpp:382-398): VPU_4_0 takes the
// LEGACY mapping (usesLegacyMapping, device < NPU_5_0) where f16 ->
// FLOAT16 and si32 -> BFLOAT16 (the weight-table workaround, :388-391).
//
// Cross-checks: the round-32 five spill byte-classes (29/34/83/251/4045)
// and the two r30 attr prices (1681/23051, the DDR->CMX directions).
#include <cstdio>
#include <array>
#include <vector>
#include <string>
#include <vpu_cost_model.h>

// The reference's own embedded NPU40XX model (the build-tree generated
// header the reference binary itself was compiled with).
#include "cost_model_data_4_0.hpp.inc"

namespace {

struct Query {
    const char* name;
    std::array<unsigned int, 4> tensor;  // {W, H, C, N}
    VPUNN::DataType dtype;
    VPUNN::MemoryLocation src;
    VPUNN::MemoryLocation dst;
    unsigned int expect;  // 0 = no expectation pinned yet (the oracle run)
};

}  // namespace

int main() {
    // CostModelFactory::createCostModel (NPU40XX cost_model_factory.cpp:38-48):
    // VPU_4_0, the default (non-FAST) model, VPUNN_CACHE_SIZE = 8192,
    // batch 1, no cache data.
    VPUNN::VPUCostModel model(VPUNN::VPUDevice::VPU_4_0, COST_MODEL_4_0, COST_MODEL_4_0_SIZE,
                              /*copy_model_data*/ false, /*profile*/ false,
                              /*cache_size*/ 8192, /*batch_size*/ 1,
                              /*dpu_cache_data*/ nullptr, /*dpu_cache_data_length*/ 0);

    // getVPUNNTensor keeps Layout::ZXY / sparsity=false (the defaults).
    const std::vector<Query> queries = {
        // ---- the ROUND-32 five spill byte-classes (the pin cross-check) ----
        {"[1,1,1,1]f16      (the Multiply_1 spill class, 2 B)",
         {1, 1, 1, 1}, VPUNN::DataType::FLOAT16, VPUNN::MemoryLocation::CMX, VPUNN::MemoryLocation::CMX, 29},
        {"[1,1,1,64]f16     (the rotary Sin/Cos class, 128 B)",
         {64, 1, 1, 1}, VPUNN::DataType::FLOAT16, VPUNN::MemoryLocation::CMX, VPUNN::MemoryLocation::CMX, 34},
        {"[32,16,1,1]f16    (the const re-staging class, 1,024 B)",
         {1, 1, 16, 32}, VPUNN::DataType::FLOAT16, VPUNN::MemoryLocation::CMX, VPUNN::MemoryLocation::CMX, 83},
        {"[1,16,16,8]f16    (the Add_1 spill class, 4,096 B)",
         {8, 16, 16, 1}, VPUNN::DataType::FLOAT16, VPUNN::MemoryLocation::CMX, VPUNN::MemoryLocation::CMX, 251},
        {"[1,32,1,1152]f16  (the SDPA spill class, 73,728 B)",
         {1152, 1, 32, 1}, VPUNN::DataType::FLOAT16, VPUNN::MemoryLocation::CMX, VPUNN::MemoryLocation::CMX, 4045},
        // ---- THE SEVEN ROUND-33 CANDIDATES (the round's own target) ----
        {"[8,64,1,1,4]si32  (the SDPA weights-table class, 8,192 B x5)",
         {1, 1, 64, 8}, VPUNN::DataType::BFLOAT16, VPUNN::MemoryLocation::CMX, VPUNN::MemoryLocation::CMX, 83},
        {"[1,8,384,64]f16   (the present-KV staging class, 393,216 B x2)",
         {64, 384, 8, 1}, VPUNN::DataType::FLOAT16, VPUNN::MemoryLocation::CMX, VPUNN::MemoryLocation::CMX, 21453},
        // ---- the r30 ATTR directions (the DDR->CMV cross-check) ----
        {"[8,64,1,1,4]si32  DDR_TO_CMX (the attr price 1,681)",
         {1, 1, 64, 8}, VPUNN::DataType::BFLOAT16, VPUNN::MemoryLocation::DRAM, VPUNN::MemoryLocation::CMX, 1681},
        {"[1,8,384,64]f16   DDR_TO_CMX (the attr price 23,051)",
         {64, 384, 8, 1}, VPUNN::DataType::FLOAT16, VPUNN::MemoryLocation::DRAM, VPUNN::MemoryLocation::CMX, 23051},
    };

    int fails = 0;
    for (const auto& q : queries) {
        const VPUNN::VPUTensor t(q.tensor, q.dtype);
        const auto cost = model.DMA(VPUNN::VPUDevice::VPU_4_0, t, t, q.src, q.dst);
        const char* mark = "OK ";
        if (q.expect != 0 && cost != q.expect) {
            mark = "FAIL";
            ++fails;
        }
        std::printf("%s %-52s -> %u (expect %u)\n", mark, q.name, cost, q.expect);
    }
    std::printf(fails == 0 ? "ALL CHECKS PASS\n" : "%d CHECK(S) FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
