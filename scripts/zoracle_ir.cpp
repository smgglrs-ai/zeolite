// corpus prep: read a model (ONNX or OV IR) with the openvino wheel's
// libopenvino.so and serialize it to OV IR xml+bin — the fixed corpus
// inputs for the vpux golden harness. One-off corpus-prep tool (the
// golden driver itself needs no openvino: it feeds xml+bin straight to
// the vcl C ABI).
// usage: zoracle_ir <input.(onnx|xml)> <out_prefix>
#include <openvino/openvino.hpp>

#include <cstdio>
#include <fstream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "args\n"); return 2; }
    const char* in = argv[1];
    std::string prefix = argv[2];

    ov::Core core;
    std::shared_ptr<ov::Model> model;
    try {
        model = core.read_model(in);
    } catch (const std::exception& e) {
        fprintf(stderr, "read_model(%s): %s\n", in, e.what());
        return 1;
    }
    fprintf(stderr, "model: %s — %zu params, %zu results, %zu ops\n",
            in, model->get_parameters().size(), model->get_results().size(),
            model->get_ops().size());

    std::string xml = prefix + ".xml";
    std::string bin = prefix + ".bin";
    ov::pass::Serialize(xml, bin).run_on_model(model);
    fprintf(stderr, "wrote %s / %s\n", xml.c_str(), bin.c_str());
    return 0;
}
