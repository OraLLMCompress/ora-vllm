// Standalone C++ fast-dispatch launcher for ora-vllm dense GGUF exact-wire.
// Registers all operators strictly under torch.ops.ora_vllm.* so there is zero
// symbol or TorchLibrary collision with unmodified upstream humming-kernels==0.1.19.
#include "./exact_wire.h"

COMMON_TORCH_LIBRARY(ora_vllm, m) {
  m.def("register_raw_kernel(str cubin_path, str symbol, int dynamic_smem, int carveout_percent) -> int");
  m.def("gguf_exact_dense_plan_epoch() -> int");
  m.def(
      "has_gguf_exact_dense_plan("
      "int device_index, int fmt_id, int wire_n, int shape_k, int valid_n, bool has_bias, "
      "int prefill_mode_id, bool allow_scratch) -> bool");
  m.def(
      "publish_gguf_exact_dense_plan("
      "int device_index, int fmt_id, int wire_n, int shape_k, int valid_n, bool has_bias, "
      "int prefill_mode_id, bool allow_scratch, int fmt_words, bool fmt_has_dscale, "
      "bool fmt_needs_table, bool use_pdl, int max_split_partials, int max_split_counters, "
      "int expected_epoch, Tensor? lut, Tensor dense_ladder, Tensor ws_meta, Tensor ws_panels, "
      "Tensor ws_gemm_configs) -> bool");
  m.def("clear_gguf_exact_dense_plans() -> ()");
  m.def(
      "launch_gguf_exact_dense("
      "Tensor x, Tensor wire, Tensor? dscale, Tensor? bias, Tensor? locks, "
      "int fmt_id, int prefill_mode_id, int allow_scratch_mode, int valid_n, int workspace_slot) -> Tensor");
  m.def(
      "launch_gguf_exact_dense.out("
      "Tensor x, Tensor wire, Tensor? dscale, Tensor? bias, Tensor? locks, "
      "int fmt_id, int prefill_mode_id, int allow_scratch_mode, int valid_n, int workspace_slot, "
      "Tensor(a!) out) -> ()");
  m.def(
      "_gguf_exact_dense_fallback("
      "Tensor x, Tensor wire, Tensor? dscale, Tensor? bias, Tensor? locks, "
      "int fmt_id, int prefill_mode_id, int allow_scratch_mode, int valid_n, int workspace_slot) -> Tensor");
  m.def(
      "_gguf_exact_dense_fallback_out("
      "Tensor x, Tensor wire, Tensor? dscale, Tensor? bias, Tensor? locks, "
      "int fmt_id, int prefill_mode_id, int allow_scratch_mode, int valid_n, int workspace_slot, "
      "Tensor(a!) out) -> ()");
};

COMMON_TORCH_LIBRARY_IMPL(ora_vllm, CUDA, m) {
  m.impl("launch_gguf_exact_dense", COMMON_TORCH_BOX(&exact_wire::launch_gguf_exact_dense));
  m.impl("launch_gguf_exact_dense.out", COMMON_TORCH_BOX(&exact_wire::launch_gguf_exact_dense_out));
  m.impl("publish_gguf_exact_dense_plan", COMMON_TORCH_BOX(&exact_wire::publish_gguf_exact_dense_plan));
};

COMMON_TORCH_LIBRARY_IMPL(ora_vllm, Undefined, m) {
  m.impl("register_raw_kernel", COMMON_TORCH_BOX(&exact_wire::register_raw_kernel));
  m.impl("gguf_exact_dense_plan_epoch", COMMON_TORCH_BOX(&exact_wire::gguf_exact_dense_plan_epoch));
  m.impl("has_gguf_exact_dense_plan", COMMON_TORCH_BOX(&exact_wire::has_gguf_exact_dense_plan));
  m.impl("clear_gguf_exact_dense_plans", COMMON_TORCH_BOX(&exact_wire::clear_gguf_exact_dense_plans));
};

COMMON_TORCH_LIBRARY_IMPL(ora_vllm, CPU, m) {
  m.impl("publish_gguf_exact_dense_plan", COMMON_TORCH_BOX(&exact_wire::publish_gguf_exact_dense_plan));
};

COMMON_TORCH_LIBRARY_IMPL(ora_vllm, Meta, m) {
  m.impl("launch_gguf_exact_dense.out", COMMON_TORCH_BOX(&exact_wire::launch_gguf_exact_dense_out_meta));
};
