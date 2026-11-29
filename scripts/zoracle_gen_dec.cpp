// corpus prep: a fully-static 2-layer transformer decoder in OV IR — the
// LLM-class corpus entry (embedding + 2x{QKV GEMM, RoPE, GQA, O GEMM,
// SwiLU FFN} + lm_head, f16, hidden 128, 2 q heads / 1 kv head, seq 8).
// Deterministic pseudorandom constant weights (seeded LCG) so the IR is
// reproducible bit-for-bit across regenerations.
// usage: zoracle_gen_dec <out_prefix>
#include <openvino/openvino.hpp>
#include <openvino/op/op.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/result.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/split.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/softmax.hpp>
#include <openvino/op/sigmoid.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/pass/serialize.hpp>

#include <cstdio>
#include <vector>

// The internal RoPE/GQA classes are re-declared locally (same as
// zoracle_attn.cpp — the wheel exports them without headers).
namespace ov {
namespace op {
namespace internal {

class RoPE : public Op {
public:
    OPENVINO_OP("RoPE", "ie_internal_opset", Op);
    RoPE() = default;
    struct Config {
        size_t slice_start = 0;
        size_t slice_stop = 0;
        bool input_trans0213 = false;
        bool output_trans0213 = false;
        bool is_interleaved = false;
        bool input_interleaved = false;
        size_t rotary_ndims = 0;
        bool is_chatglm = false;
        bool support_2d_rope = false;
        bool is_qwen = false;
        bool use_rope_cache = false;
        bool support_3d_rope = false;
        bool is_ltx_video = false;
        size_t cos_sin_ndims = 0;
        size_t head_cnt = 0;
        size_t head_size = 0;
        int gather_position_arg_id = 0;
    };
    RoPE(const OutputVector& args, const Config& config);
    const Config& get_config() const;
    void set_config(const Config& config);
    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;
    char _layout_pad[128]{};
};

enum class GroupQueryAttentionQuantType { NONE, PER_TENSOR, PER_CHANNEL };

class GroupQueryAttention : public Op {
public:
    OPENVINO_OP("GroupQueryAttention");
    GroupQueryAttention() = default;
    GroupQueryAttention(const ov::OutputVector& args, int64_t num_heads, int64_t kv_num_heads,
                        float scale, bool do_rotary, bool rotary_interleaved,
                        int64_t kv_cache_bit_width = 0,
                        GroupQueryAttentionQuantType k_quant_type = GroupQueryAttentionQuantType::NONE,
                        GroupQueryAttentionQuantType v_quant_type = GroupQueryAttentionQuantType::NONE,
                        int64_t local_window_size = -1, bool sliding_window_cache = false,
                        bool smooth_softmax = false, bool causal = true);
    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;
    char _layout_pad[128]{};
};

}  // namespace internal
}  // namespace op
}  // namespace ov

static uint32_t st = 42;
static float prng() {
    st = st * 1664525 + 1013904223; st ^= st >> 13;
    return (float)((int)((st >> 8) % 33) - 16) / 16.0f;
}

using ov::op::v0::Parameter;
using ov::op::v0::Constant;
using ov::op::v0::MatMul;
using ov::op::v0::Result;
using ov::op::v1::Add;
using ov::op::v1::Multiply;

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "args\n"); return 2; }
    std::string prefix = argv[1];

    const size_t SEQ = 8, H = 128, QH = 2, KVH = 1, HD = 64, FF = 256, VOCAB = 96, LAYERS = 2;
    const size_t HALF = HD / 2;
    ov::element::Type_t f16 = ov::element::Type_t::f16;

    auto mkconst = [&](const ov::Shape& sh) {
        std::vector<float> w;
        w.reserve(ov::shape_size(sh));
        for (size_t i = 0; i < ov::shape_size(sh); i++) w.push_back(prng());
        return Constant::create(f16, sh, w);
    };

    ov::ParameterVector params;
    auto ids = std::make_shared<Parameter>(ov::element::i32, ov::Shape{SEQ});
    ids->set_friendly_name("input_ids");
    params.push_back(ids);

    // embedding [VOCAB, H] (Gather rows — the OV embedding lowering)
    auto embed = mkconst(ov::Shape{VOCAB, H});
    std::shared_ptr<ov::Node> x = std::make_shared<ov::op::v8::Gather>(
        embed->output(0), ids->output(0),
        Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0})->output(0));
    x->set_friendly_name("embedding");

    // cos/sin caches [SEQ, HALF] (shared across layers)
    auto cosc = std::make_shared<Parameter>(f16, ov::Shape{SEQ, HALF});
    cosc->set_friendly_name("cos_cache");
    params.push_back(cosc);
    auto sinc = std::make_shared<Parameter>(f16, ov::Shape{SEQ, HALF});
    sinc->set_friendly_name("sin_cache");
    params.push_back(sinc);

    for (size_t l = 0; l < LAYERS; l++) {
        std::string ln = std::to_string(l);
        // ---- attention block ----
        auto wqkv = mkconst(ov::Shape{H, (QH + 2 * KVH) * HD});
        (void)wqkv;
        // three separate projections (Split is even-only in OV opset1)
        auto wq = mkconst(ov::Shape{H, QH * HD});
        auto wkv = mkconst(ov::Shape{H, 2 * KVH * HD});
        auto qm = std::make_shared<MatMul>(x->output(0), wq->output(0), false, false);
        auto kvm = std::make_shared<MatMul>(x->output(0), wkv->output(0), false, false);
        qm->set_friendly_name("q_" + ln);
        kvm->set_friendly_name("kv_" + ln);
        auto qkv3 = std::make_shared<ov::op::v1::Split>(
            kvm->output(0),
            Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{1}), 2);
        auto q = std::make_shared<ov::op::v1::Reshape>(
            qm->output(0),
            Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, (int64_t)SEQ, (int64_t)QH, (int64_t)HD}),
            true);
        auto k = std::make_shared<ov::op::v1::Reshape>(
            qkv3->output(0),
            Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, (int64_t)SEQ, (int64_t)KVH, (int64_t)HD}),
            true);
        auto v = std::make_shared<ov::op::v1::Reshape>(
            qkv3->output(1),
            Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, (int64_t)SEQ, (int64_t)KVH, (int64_t)HD}),
            true);

        ov::op::internal::RoPE::Config cfg;
        cfg.is_interleaved = true;
        cfg.rotary_ndims = HD;
        cfg.cos_sin_ndims = HALF;
        cfg.head_cnt = QH;
        cfg.head_size = HD;
        auto qr = std::make_shared<ov::op::internal::RoPE>(
            ov::OutputVector{q->output(0), cosc->output(0), sinc->output(0)}, cfg);
        qr->set_friendly_name("rope_q_" + ln);
        auto kr = std::make_shared<ov::op::internal::RoPE>(
            ov::OutputVector{k->output(0), cosc->output(0), sinc->output(0)}, cfg);
        kr->set_friendly_name("rope_k_" + ln);

        // explicit STATIC attention (QK^T -> softmax -> PV) over the full
        // window — fully static, no seqlens inputs.
        auto tr = [&](ov::Output<ov::Node> t, const std::vector<int64_t>& perm) {
            return std::make_shared<ov::op::v1::Transpose>(
                t, Constant::create(ov::element::i64, ov::Shape{perm.size()}, perm));
        };
        auto qt = tr(qr->output(0), std::vector<int64_t>{0, 2, 1, 3}); // [1,QH,SEQ,HD]
        auto kt = tr(kr->output(0), std::vector<int64_t>{0, 2, 3, 1}); // [1,QH,HD,SEQ]
        auto vt = tr(v->output(0), std::vector<int64_t>{0, 2, 1, 3});  // [1,QH,SEQ,HD]
        auto scores = std::make_shared<MatMul>(qt->output(0), kt->output(0), false, false);
        scores->set_friendly_name("qk_" + ln);
        auto probs = std::make_shared<ov::op::v8::Softmax>(scores->output(0), -1);
        probs->set_friendly_name("softmax_" + ln);
        auto pv = std::make_shared<MatMul>(probs->output(0), vt->output(0), false, false);
        pv->set_friendly_name("pv_" + ln);
        // [1,QH,SEQ,HD] -> [SEQ, QH*HD]
        auto back = tr(pv->output(0), std::vector<int64_t>{0, 2, 1, 3});
        auto attn = std::make_shared<ov::op::v1::Reshape>(
            back->output(0),
            Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{(int64_t)SEQ, -1}),
            true);
        auto wo = mkconst(ov::Shape{QH * HD, H});
        auto proj = std::make_shared<MatMul>(attn->output(0), wo->output(0), false, false);
        proj->set_friendly_name("o_proj_" + ln);
        x = std::make_shared<Add>(x->output(0), proj->output(0));
        x->set_friendly_name("res_attn_" + ln);

        // ---- FFN block: SwiLU (swish(gate)*up) ----
        auto wg = mkconst(ov::Shape{H, FF});
        auto gate = std::make_shared<MatMul>(x->output(0), wg->output(0), false, false);
        auto wu = mkconst(ov::Shape{H, FF});
        auto up = std::make_shared<MatMul>(x->output(0), wu->output(0), false, false);
        auto swish = std::make_shared<Multiply>(
            gate->output(0),
            std::make_shared<ov::op::v0::Sigmoid>(gate->output(0))->output(0));
        auto hid = std::make_shared<Multiply>(swish->output(0), up->output(0));
        auto wd = mkconst(ov::Shape{FF, H});
        auto ffn = std::make_shared<MatMul>(hid->output(0), wd->output(0), false, false);
        x = std::make_shared<Add>(x->output(0), ffn->output(0));
        x->set_friendly_name("res_ffn_" + ln);
    }

    auto lm = mkconst(ov::Shape{H, VOCAB});
    auto logits = std::make_shared<MatMul>(x->output(0), lm->output(0), false, false);
    logits->set_friendly_name("lm_head");
    auto res = std::make_shared<Result>(logits->output(0));
    res->set_friendly_name("logits");
    auto model = std::make_shared<ov::Model>(ov::ResultVector{res}, params);
    model->validate_nodes_and_infer_types();

    ov::pass::Serialize(prefix + ".xml", prefix + ".bin").run_on_model(model);
    fprintf(stderr, "wrote %s.xml/.bin (%zu ops)\n", prefix.c_str(), model->get_ops().size());
    return 0;
}
