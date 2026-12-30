#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cuda.h>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "./mapped_file.h"
#include "./torch_api.h"
#include "./utils.h"

#if defined(__GNUC__) || defined(__clang__)
#define HUMMING_EXACT_WIRE_HIDDEN __attribute__((visibility("hidden")))
#else
#define HUMMING_EXACT_WIRE_HIDDEN
#endif

namespace HUMMING_EXACT_WIRE_HIDDEN exact_wire {

constexpr int64_t kRows = 128;
constexpr int64_t kChunkK = 256;
constexpr int64_t kWsGroup = 128;
constexpr int64_t kWsAlignRows = 8;
constexpr int64_t kWsMinOutChunkRows = 1536;
constexpr int64_t kWsActCapBytes = 96LL * 1024 * 1024;
constexpr int64_t kWsAllocatorHeadroom = 4LL * 1024 * 1024;
constexpr uint64_t kUint32Max = 0xFFFFFFFFULL;
constexpr int64_t kNumFormats = 16;
constexpr int64_t kNumPrefillModes = 3;

struct FormatMeta {
  int64_t words;
  bool has_dscale;
  bool needs_table;
  int64_t table_bytes;
};

constexpr std::array<FormatMeta, kNumFormats> kFormatMeta = {{
    {21, false, false, 0},     // 0: Q2_K
    {27, true, false, 0},      // 1: Q3_K
    {36, false, false, 0},     // 2: Q4_K
    {44, false, false, 0},     // 3: Q5_K
    {52, true, false, 0},      // 4: Q6_K
    {16, true, true, 2048},    // 5: IQ2_XXS
    {18, true, true, 4096},    // 6: IQ2_XS
    {20, true, true, 8192},    // 7: IQ2_S
    {24, true, true, 1024},    // 8: IQ3_XXS
    {27, true, true, 2048},    // 9: IQ3_S
    {12, true, true, 4096},    // 10: IQ1_S
    {14, false, true, 4096},   // 11: IQ1_M
    {36, false, false, 0},     // 12: IQ4_NL
    {34, false, false, 0},     // 13: IQ4_XS
    {34, false, false, 0},     // 14: MXFP4
    {9, false, false, 0},      // 15: Q1_0
}};

inline uint64_t get_context_id(CUcontext context) {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
  unsigned long long id = 0;
  check_curesult(cuCtxGetId(context, &id), "cuCtxGetId");
  return static_cast<uint64_t>(id);
#else
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(context));
#endif
}

inline bool resolve_allow_scratch_env(int64_t allow_scratch_mode) {
  if (allow_scratch_mode == 0) return false;
  if (allow_scratch_mode > 0) return true;
  // allow_scratch_mode < 0 -> consult ORA_PREFILL_SCRATCH (default true),
  // matching ora_vllm.kernels.config.switches.on().
  std::string v;
#ifdef _MSC_VER
  char *buf = nullptr;
  size_t len = 0;
  if (_dupenv_s(&buf, &len, "ORA_PREFILL_SCRATCH") != 0 || buf == nullptr) {
    return true;
  }
  v.assign(buf);
  std::free(buf);
#else
  const char *raw = std::getenv("ORA_PREFILL_SCRATCH");
  if (raw == nullptr) return true;
  v.assign(raw);
#endif
  auto is_space = [](unsigned char ch) { return std::isspace(ch) != 0; };
  size_t b = 0;
  while (b < v.size() && is_space(static_cast<unsigned char>(v[b]))) ++b;
  size_t e = v.size();
  while (e > b && is_space(static_cast<unsigned char>(v[e - 1]))) --e;
  v = v.substr(b, e - b);
  for (char &ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (v == "0" || v == "false" || v == "off" || v == "no") return false;
  if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
  return true;
}

struct RegisteredRawKernel {
  std::shared_ptr<const MappedFile> cubin;
  std::string cubin_path;
  std::string symbol;
  uint32_t dynamic_smem;
  int32_t carveout_percent;  // -1 = unset (driver default)
};

struct LoadedRawKernel {
  CUmodule module;
  CUfunction func;
};

static std::shared_mutex g_raw_kernel_mutex;
static std::unordered_map<std::string, int64_t> g_raw_key_ids;
static std::unordered_map<int64_t, RegisteredRawKernel> g_registered_raw_kernels;
static std::unordered_map<uint64_t, std::unordered_map<int64_t, LoadedRawKernel>> g_loaded_raw_kernels;

inline std::string raw_kernel_key(
    const std::string &cubin_path, const std::string &symbol, uint32_t dynamic_smem, int32_t carveout_percent) {
  std::string key = cubin_path;
  key.push_back('\0');
  key.append(symbol);
  key.push_back('\0');
  key.append(std::to_string(dynamic_smem));
  key.push_back('\0');
  key.append(std::to_string(carveout_percent));
  return key;
}

inline int64_t register_raw_kernel(
    const std::string &cubin_path,
    const std::string &symbol,
    int64_t dynamic_smem,
    int64_t carveout_percent) {
  ASSERT_CHECK(!cubin_path.empty(), "cubin_path must be non-empty");
  ASSERT_CHECK(!symbol.empty(), "symbol must be non-empty");
  ASSERT_CHECK(dynamic_smem >= 0 && dynamic_smem <= static_cast<int64_t>(kUint32Max),
               "invalid dynamic_smem: ", dynamic_smem);
  ASSERT_CHECK(carveout_percent == -1 || (carveout_percent >= 0 && carveout_percent <= 100),
               "carveout_percent must be -1 or in [0, 100], got ", carveout_percent);
  uint32_t dyn_u32 = static_cast<uint32_t>(dynamic_smem);
  int32_t carve_i32 = static_cast<int32_t>(carveout_percent);
  std::string key = raw_kernel_key(cubin_path, symbol, dyn_u32, carve_i32);
  {
    std::shared_lock lock(g_raw_kernel_mutex);
    auto it = g_raw_key_ids.find(key);
    if (it != g_raw_key_ids.end()) return it->second;
  }

  auto cubin = std::make_shared<MappedFile>(cubin_path);
  int64_t hash_id = static_cast<int64_t>(manual_crc64(key) & 0x7FFFFFFFFFFFFFFFULL);

  std::unique_lock lock(g_raw_kernel_mutex);
  auto it = g_raw_key_ids.find(key);
  if (it != g_raw_key_ids.end()) return it->second;

  auto reg_it = g_registered_raw_kernels.find(hash_id);
  bool no_collision =
      reg_it == g_registered_raw_kernels.end() ||
      (reg_it->second.cubin_path == cubin_path &&
       reg_it->second.symbol == symbol &&
       reg_it->second.dynamic_smem == dyn_u32 &&
       reg_it->second.carveout_percent == carve_i32);
  ASSERT_CHECK(no_collision, "raw kernel id collision for ", cubin_path, ":", symbol);
  if (reg_it == g_registered_raw_kernels.end()) {
    g_registered_raw_kernels.emplace(
        hash_id, RegisteredRawKernel{std::move(cubin), cubin_path, symbol, dyn_u32, carve_i32});
  }
  g_raw_key_ids.emplace(std::move(key), hash_id);
  return hash_id;
}

inline void configure_raw_kernel_smem(CUfunction func, uint32_t dynamic_smem, int32_t carveout_percent) {
  int static_smem = 0;
  check_curesult(
      cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func),
      "cuFuncGetAttribute(SHARED_SIZE_BYTES)");
  int64_t total_smem = static_cast<int64_t>(static_smem) + static_cast<int64_t>(dynamic_smem);
  bool big = total_smem > 48LL * 1024;
  if (!big && carveout_percent < 0) return;

  CUdevice device;
  check_curesult(cuCtxGetDevice(&device), "cuCtxGetDevice");
  if (big) {
    int max_optin = 0;
    check_curesult(
        cuDeviceGetAttribute(&max_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device),
        "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)");
    ASSERT_CHECK(total_smem <= max_optin,
                 "Requested shared memory (", static_smem, " static + ", dynamic_smem,
                 " dynamic = ", total_smem, " B) exceeds opt-in limit (", max_optin, " B)");
    check_curesult(
        cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(dynamic_smem)),
        "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
  }
  int percent = 100;
  if (!big) {
    int max_smem = 0;
    int reserved = 0;
    check_curesult(
        cuDeviceGetAttribute(&max_smem, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, device),
        "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)");
    check_curesult(
        cuDeviceGetAttribute(&reserved, CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK, device),
        "cuDeviceGetAttribute(RESERVED_SHARED_MEMORY_PER_BLOCK)");
    int64_t needed = total_smem + static_cast<int64_t>(reserved);
    int needed_pct = static_cast<int>(std::min<int64_t>(100, (needed * 100 + max_smem - 1) / max_smem));
    percent = std::max(needed_pct, static_cast<int>(carveout_percent));
  }
  check_curesult(
      cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, percent),
      "cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT)");
}

inline CUfunction get_or_load_raw_kernel(int64_t kernel_id, uint64_t ctx_id) {
  std::shared_ptr<const MappedFile> cubin;
  std::string symbol;
  uint32_t dynamic_smem = 0;
  int32_t carveout_percent = -1;
  {
    std::shared_lock lock(g_raw_kernel_mutex);
    auto ctx_it = g_loaded_raw_kernels.find(ctx_id);
    if (ctx_it != g_loaded_raw_kernels.end()) {
      auto k_it = ctx_it->second.find(kernel_id);
      if (k_it != ctx_it->second.end()) return k_it->second.func;
    }
    auto reg_it = g_registered_raw_kernels.find(kernel_id);
    ASSERT_CHECK(reg_it != g_registered_raw_kernels.end(), "raw kernel not registered: ", kernel_id);
    cubin = reg_it->second.cubin;
    symbol = reg_it->second.symbol;
    dynamic_smem = reg_it->second.dynamic_smem;
    carveout_percent = reg_it->second.carveout_percent;
  }

  struct ModuleGuard {
    CUmodule mod = nullptr;
    ~ModuleGuard() {
      if (mod != nullptr) cuModuleUnload(mod);
    }
  };
  ModuleGuard guard;
  LoadedRawKernel loaded = {};
  check_curesult(cuModuleLoadData(&guard.mod, cubin->data()), "cuModuleLoadData");
  loaded.module = guard.mod;
  check_curesult(cuModuleGetFunction(&loaded.func, loaded.module, symbol.c_str()), "cuModuleGetFunction");
  configure_raw_kernel_smem(loaded.func, dynamic_smem, carveout_percent);

  std::unique_lock lock(g_raw_kernel_mutex);
  auto &ctx_map = g_loaded_raw_kernels[ctx_id];
  auto [it, inserted] = ctx_map.emplace(kernel_id, loaded);
  if (inserted) {
    guard.mod = nullptr;
  } else {
    CUmodule dup = guard.mod;
    guard.mod = nullptr;
    check_curesult(cuModuleUnload(dup), "cuModuleUnload");
  }
  return it->second.func;
}

inline void launch_raw_cu(
    CUfunction func,
    void **kernel_args,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz,
    uint32_t bx,
    uint32_t shared_bytes,
    CUstream stream,
    bool pdl) {
  ASSERT_CHECK(gx >= 1 && gy >= 1 && gy <= 65535 && gz >= 1 && gz <= 65535,
               "CUDA grid (", gx, ", ", gy, ", ", gz, ") exceeds hardware limits");
  ASSERT_CHECK(bx >= 1 && bx <= 1024, "CUDA block (", bx, ", 1, 1) exceeds 1024 threads");
  if (pdl) {
    CUlaunchAttribute attr = {};
    attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr.value.programmaticStreamSerializationAllowed = 1;
    CUlaunchConfig config = {};
    config.gridDimX = gx;
    config.gridDimY = gy;
    config.gridDimZ = gz;
    config.blockDimX = bx;
    config.blockDimY = 1;
    config.blockDimZ = 1;
    config.sharedMemBytes = shared_bytes;
    config.hStream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    check_curesult(cuLaunchKernelEx(&config, func, kernel_args, nullptr), "cuLaunchKernelEx");
    return;
  }
  check_curesult(
      cuLaunchKernel(func, gx, gy, gz, bx, 1, 1, shared_bytes, stream, kernel_args, nullptr),
      "cuLaunchKernel");
}

struct DensePlanKey {
  int64_t device_index;
  int64_t fmt_id;
  int64_t wire_n;
  int64_t shape_k;
  int64_t valid_n;
  bool has_bias;
  int64_t prefill_mode_id;
  bool allow_scratch;

  bool operator==(const DensePlanKey &o) const {
    return device_index == o.device_index && fmt_id == o.fmt_id && wire_n == o.wire_n &&
           shape_k == o.shape_k && valid_n == o.valid_n && has_bias == o.has_bias &&
           prefill_mode_id == o.prefill_mode_id && allow_scratch == o.allow_scratch;
  }
};

struct DensePlanKeyHash {
  size_t operator()(const DensePlanKey &k) const {
    size_t h = std::hash<int64_t>{}(k.device_index);
    auto mix = [&](size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(std::hash<int64_t>{}(k.fmt_id));
    mix(std::hash<int64_t>{}(k.wire_n));
    mix(std::hash<int64_t>{}(k.shape_k));
    mix(std::hash<int64_t>{}(k.valid_n));
    mix(std::hash<bool>{}(k.has_bias));
    mix(std::hash<int64_t>{}(k.prefill_mode_id));
    mix(std::hash<bool>{}(k.allow_scratch));
    return h;
  }
};

struct DenseExactInterval {
  int64_t min_m;  // exclusive lower bound
  int64_t max_m;  // inclusive upper bound (strictly bounded: max_m > min_m)
  int64_t raw_kernel_id;
  CUfunction cached_func;
  int64_t tile_n;
  int64_t kT;
  int64_t split_k;
  uint32_t block_threads;
  uint32_t dynamic_smem;
};

struct WsI8PanelPlan {
  int64_t row_offset;
  int64_t panel_n;
  int64_t valid_panel_n;
  int64_t pad_n;
  int64_t code_rows;
  int64_t dq_kernel_id;
  CUfunction cached_dq_func;
  uint32_t dq_block_threads;
  uint32_t dq_smem;
  std::vector<int64_t> gemm_configs;
  Tensor gemm_configs_cpu;
};

struct DenseExactPlan {
  uint64_t cached_ctx_id = 0;
  int64_t wire_n = 0;
  int64_t shape_k = 0;
  int64_t valid_n = 0;
  int64_t fmt_words = 0;
  bool fmt_has_dscale = false;
  bool fmt_needs_table = false;
  bool use_pdl = false;
  int64_t max_split_partials = 0;
  int64_t max_split_counters = 0;
  std::optional<Tensor> lut;
  std::vector<DenseExactInterval> dense_intervals;

  bool has_ws_i8 = false;
  int64_t ws_min_m = 0;
  int64_t ws_act_kernel_id = 0;
  CUfunction cached_ws_act_func = nullptr;
  uint32_t ws_act_block_threads = 0;
  int64_t ws_locks_numel = 0;
  int64_t ws_scratch_bytes = 0;
  std::vector<WsI8PanelPlan> ws_panels;
};

static std::shared_mutex g_dense_plan_mutex;
static std::unordered_map<DensePlanKey, std::shared_ptr<const DenseExactPlan>, DensePlanKeyHash> g_dense_exact_plans;
static std::atomic<int64_t> g_plan_epoch{0};

inline int64_t gguf_exact_dense_plan_epoch() {
  return g_plan_epoch.load(std::memory_order_acquire);
}

inline bool has_gguf_exact_dense_plan(
    int64_t device_index,
    int64_t fmt_id,
    int64_t wire_n,
    int64_t shape_k,
    int64_t valid_n,
    bool has_bias,
    int64_t prefill_mode_id,
    bool allow_scratch) {
  DensePlanKey key{device_index, fmt_id, wire_n, shape_k, valid_n, has_bias, prefill_mode_id, allow_scratch};
  std::shared_lock lock(g_dense_plan_mutex);
  return g_dense_exact_plans.find(key) != g_dense_exact_plans.end();
}

inline bool publish_gguf_exact_dense_plan(
    int64_t device_index,
    int64_t fmt_id,
    int64_t wire_n,
    int64_t shape_k,
    int64_t valid_n,
    bool has_bias,
    int64_t prefill_mode_id,
    bool allow_scratch,
    int64_t fmt_words,
    bool fmt_has_dscale,
    bool fmt_needs_table,
    bool use_pdl,
    int64_t max_split_partials,
    int64_t max_split_counters,
    int64_t expected_epoch,
    std::optional<Tensor> lut,
    Tensor dense_ladder,
    Tensor ws_meta,
    Tensor ws_panels,
    Tensor ws_gemm_configs) {
  ASSERT_CHECK(device_index >= 0, "bad device_index: ", device_index);
  ASSERT_CHECK(fmt_id >= 0 && fmt_id < kNumFormats, "bad fmt_id: ", fmt_id);
  ASSERT_CHECK(prefill_mode_id >= 0 && prefill_mode_id < kNumPrefillModes,
               "bad prefill_mode_id: ", prefill_mode_id);
  ASSERT_CHECK(wire_n > 0 && wire_n % kRows == 0 && static_cast<uint64_t>(wire_n) <= kUint32Max,
               "bad wire_n: ", wire_n);
  ASSERT_CHECK(shape_k > 0 && shape_k % kChunkK == 0 && static_cast<uint64_t>(shape_k) <= kUint32Max,
               "bad shape_k: ", shape_k);
  ASSERT_CHECK(0 < valid_n && valid_n <= wire_n && static_cast<uint64_t>(valid_n) <= kUint32Max,
               "bad valid_n: ", valid_n);
  const FormatMeta &fmeta = kFormatMeta[static_cast<size_t>(fmt_id)];
  ASSERT_CHECK(fmt_words == fmeta.words && fmt_has_dscale == fmeta.has_dscale &&
                   fmt_needs_table == fmeta.needs_table,
               "format metadata mismatch for fmt_id=", fmt_id);
  ASSERT_CHECK(max_split_partials > 0 && max_split_counters > 0, "bad split capacity");
  ASSERT_CHECK(dense_ladder.get_device() < 0 && dense_ladder.is_contiguous() &&
                   dense_ladder.scalar_type() == ScalarType::Long &&
                   dense_ladder.dim() == 2 && dense_ladder.size(1) == 8,
               "dense_ladder must be contiguous CPU int64 (N, 8)");
  ASSERT_CHECK(ws_meta.get_device() < 0 && ws_meta.is_contiguous() &&
                   ws_meta.scalar_type() == ScalarType::Long && ws_meta.dim() == 1 &&
                   (ws_meta.size(0) == 0 || ws_meta.size(0) == 5),
               "ws_meta must be contiguous CPU int64 (0,) or (5,)");
  ASSERT_CHECK(ws_panels.get_device() < 0 && ws_panels.is_contiguous() &&
                   ws_panels.scalar_type() == ScalarType::Long &&
                   ws_panels.dim() == 2 && ws_panels.size(1) == 10,
               "ws_panels must be contiguous CPU int64 (P, 10)");
  ASSERT_CHECK(ws_gemm_configs.get_device() < 0 && ws_gemm_configs.is_contiguous() &&
                   ws_gemm_configs.scalar_type() == ScalarType::Long && ws_gemm_configs.dim() == 1,
               "ws_gemm_configs must be contiguous CPU int64 1D");
  if (fmeta.needs_table) {
    ASSERT_CHECK(lut.has_value() && lut->is_cuda() && lut->get_device() == device_index &&
                     lut->is_contiguous() && lut->numel() > 0 &&
                     (reinterpret_cast<uintptr_t>(lut->data_ptr()) & 15U) == 0,
                 "lut tensor must be non-empty 16B-aligned contiguous CUDA tensor on device ", device_index);
    int64_t lut_elem = scalar_type_element_size(lut->scalar_type());
    ASSERT_CHECK(lut->numel() >= fmeta.table_bytes / lut_elem &&
                     lut->numel() * lut_elem >= fmeta.table_bytes,
                 "lut tensor too small for fmt_id=", fmt_id, ": need >= ", fmeta.table_bytes, " B");
  } else {
    ASSERT_CHECK(!lut.has_value(), "unexpected lut tensor for fmt_id=", fmt_id);
  }

  // Pre-load all raw kernels for the target device's current context outside CUDA graph capture.
  DeviceContextGuard ctx_guard(device_index);
  uint64_t ctx_id = get_context_id(ctx_guard.context());
  int64_t kb = shape_k / kChunkK;

  auto plan = std::make_shared<DenseExactPlan>();
  plan->cached_ctx_id = ctx_id;
  plan->wire_n = wire_n;
  plan->shape_k = shape_k;
  plan->valid_n = valid_n;
  plan->fmt_words = fmt_words;
  plan->fmt_has_dscale = fmt_has_dscale;
  plan->fmt_needs_table = fmt_needs_table;
  plan->use_pdl = use_pdl;
  plan->max_split_partials = max_split_partials;
  plan->max_split_counters = max_split_counters;
  plan->lut = std::move(lut);

  const int64_t *dl = static_cast<const int64_t *>(dense_ladder.data_ptr());
  int64_t n_int = dense_ladder.size(0);
  plan->dense_intervals.reserve(static_cast<size_t>(n_int));
  int64_t prev_max_m = 0;
  for (int64_t i = 0; i < n_int; ++i) {
    const int64_t *r = dl + i * 8;
    int64_t min_m = r[0];
    int64_t max_m = r[1];
    int64_t raw_id = r[2];
    int64_t tile_n = r[3];
    int64_t kT = r[4];
    int64_t split_k = r[5];
    int64_t blk_threads = r[6];
    int64_t dyn_smem = r[7];
    ASSERT_CHECK(min_m >= 0 && max_m > min_m, "bad dense interval [", min_m, ", ", max_m, "]");
    ASSERT_CHECK(i == 0 || min_m >= prev_max_m, "overlapping/unsorted dense intervals");
    ASSERT_CHECK(tile_n > 0 && wire_n % tile_n == 0, "bad tile_n: ", tile_n);
    ASSERT_CHECK(kT > 0 && static_cast<uint64_t>(kT) <= kUint32Max, "bad kT: ", kT);
    ASSERT_CHECK(split_k >= 1 && split_k <= kb, "bad split_k: ", split_k);
    ASSERT_CHECK(blk_threads >= 32 && blk_threads <= 1024 && blk_threads % 32 == 0,
                 "bad block_threads: ", blk_threads);
    ASSERT_CHECK(dyn_smem >= 0 && static_cast<uint64_t>(dyn_smem) <= kUint32Max,
                 "bad dynamic_smem: ", dyn_smem);
    CUfunction fn = get_or_load_raw_kernel(raw_id, ctx_id);
    plan->dense_intervals.push_back(DenseExactInterval{
        min_m,
        max_m,
        raw_id,
        fn,
        tile_n,
        kT,
        split_k,
        static_cast<uint32_t>(blk_threads),
        static_cast<uint32_t>(dyn_smem),
    });
    prev_max_m = max_m;
  }

  if (ws_meta.size(0) == 5) {
    const int64_t *wm = static_cast<const int64_t *>(ws_meta.data_ptr());
    int64_t ws_min_m = wm[0];
    int64_t act_id = wm[1];
    int64_t act_threads = wm[2];
    int64_t locks_numel = wm[3];
    int64_t scratch_bytes = wm[4];
    ASSERT_CHECK(ws_min_m >= 1, "bad ws_min_m: ", ws_min_m);
    ASSERT_CHECK(act_threads >= 32 && act_threads <= 1024 && act_threads % 32 == 0,
                 "bad ws_act_block_threads: ", act_threads);
    ASSERT_CHECK(locks_numel > 0, "bad ws_locks_numel: ", locks_numel);
    ASSERT_CHECK(scratch_bytes > 0, "bad ws_scratch_bytes: ", scratch_bytes);
    plan->has_ws_i8 = true;
    plan->ws_min_m = ws_min_m;
    plan->ws_act_kernel_id = act_id;
    plan->cached_ws_act_func = get_or_load_raw_kernel(act_id, ctx_id);
    plan->ws_act_block_threads = static_cast<uint32_t>(act_threads);
    plan->ws_locks_numel = locks_numel;
    plan->ws_scratch_bytes = scratch_bytes;

    const int64_t *wp = static_cast<const int64_t *>(ws_panels.data_ptr());
    const int64_t *wc = static_cast<const int64_t *>(ws_gemm_configs.data_ptr());
    int64_t wc_len = ws_gemm_configs.size(0);
    int64_t n_panels = ws_panels.size(0);
    ASSERT_CHECK(n_panels > 0, "ws_i8 plan requires >= 1 panel");
    plan->ws_panels.reserve(static_cast<size_t>(n_panels));
    int64_t k_groups = shape_k / kWsGroup;
    int64_t expected_row_off = 0;
    for (int64_t i = 0; i < n_panels; ++i) {
      const int64_t *r = wp + i * 10;
      int64_t row_off = r[0];
      int64_t panel_n = r[1];
      int64_t valid_pn = r[2];
      int64_t pad_n = r[3];
      int64_t code_rows = r[4];
      int64_t dq_id = r[5];
      int64_t dq_threads = r[6];
      int64_t dq_smem = r[7];
      int64_t cfg_off = r[8];
      int64_t cfg_len = r[9];

      ASSERT_CHECK(row_off == expected_row_off && row_off % kRows == 0,
                   "ws_panel row_offset ", row_off, " does not match expected ", expected_row_off);
      ASSERT_CHECK(panel_n > 0 && panel_n % kRows == 0 && panel_n <= wire_n - row_off,
                   "bad ws_panel panel_n: ", panel_n);
      ASSERT_CHECK(valid_pn > 0 && valid_pn <= panel_n && valid_pn <= valid_n - row_off,
                   "bad ws_panel valid_panel_n: ", valid_pn);
      ASSERT_CHECK(pad_n == panel_n - valid_pn, "bad ws_panel pad_n: ", pad_n);
      ASSERT_CHECK(code_rows > 0 && static_cast<uint64_t>(code_rows) <= kUint32Max,
                   "bad ws_panel code_rows: ", code_rows);
      ASSERT_CHECK(dq_threads >= 32 && dq_threads <= 1024 && dq_threads % 32 == 0,
                   "bad dq_block_threads: ", dq_threads);
      ASSERT_CHECK(dq_smem >= 0 && static_cast<uint64_t>(dq_smem) <= kUint32Max,
                   "bad dq_smem: ", dq_smem);
      ASSERT_CHECK(cfg_off >= 0 && cfg_len > 0 && cfg_off <= wc_len && cfg_len <= wc_len - cfg_off,
                   "ws_panel gemm_configs slice out of bounds");
      // Overflow-safe byte check: code_rows * shape_k + panel_n * k_groups * 2 <= scratch_bytes.
      ASSERT_CHECK(code_rows <= scratch_bytes / shape_k, "ws_panel code_bytes overflow");
      int64_t code_bytes = code_rows * shape_k;
      ASSERT_CHECK(panel_n <= (scratch_bytes - code_bytes) / (k_groups * 2),
                   "ws_scratch_bytes (", scratch_bytes, ") < panel requirement");

      WsI8PanelPlan p = {};
      p.row_offset = row_off;
      p.panel_n = panel_n;
      p.valid_panel_n = valid_pn;
      p.pad_n = pad_n;
      p.code_rows = code_rows;
      p.dq_kernel_id = dq_id;
      p.cached_dq_func = get_or_load_raw_kernel(dq_id, ctx_id);
      p.dq_block_threads = static_cast<uint32_t>(dq_threads);
      p.dq_smem = static_cast<uint32_t>(dq_smem);
      p.gemm_configs.assign(wc + cfg_off, wc + cfg_off + cfg_len);
      int64_t cfg_shape[1] = {cfg_len};
      p.gemm_configs_cpu = torch_empty(IntArrayRef(cfg_shape, 1), ScalarType::Long, Device(DeviceType::CPU));
      std::copy(wc + cfg_off, wc + cfg_off + cfg_len, static_cast<int64_t *>(p.gemm_configs_cpu.data_ptr()));
      plan->ws_panels.push_back(std::move(p));
      expected_row_off += valid_pn;
    }
    ASSERT_CHECK(expected_row_off == valid_n,
                 "ws_panels cover ", expected_row_off, " rows != valid_n ", valid_n);
  }

  DensePlanKey key{device_index, fmt_id, wire_n, shape_k, valid_n, has_bias, prefill_mode_id, allow_scratch};
  std::unique_lock lock(g_dense_plan_mutex);
  if (g_plan_epoch.load(std::memory_order_acquire) != expected_epoch) {
    return false;
  }
  g_dense_exact_plans[key] = std::move(plan);
  return true;
}

inline void clear_gguf_exact_dense_plans() {
  std::unique_lock lock(g_dense_plan_mutex);
  g_plan_epoch.fetch_add(1, std::memory_order_acq_rel);
  g_dense_exact_plans.clear();
}

struct ByteSpan {
  const char *name;
  uintptr_t lo;
  uintptr_t hi;
  int64_t dev;
  bool is_mut;
};

inline bool make_byte_span(const char *name, const Tensor &t, bool is_mut, ByteSpan &out) {
  int64_t n = t.numel();
  if (n == 0) return false;
  int64_t elem = scalar_type_element_size(t.scalar_type());
  uintptr_t base = reinterpret_cast<uintptr_t>(t.data_ptr());
  uintptr_t elem_u = static_cast<uintptr_t>(elem);
  if (t.is_contiguous()) {
    out = ByteSpan{name, base, base + static_cast<uintptr_t>(n) * elem_u, t.get_device(), is_mut};
    return true;
  }
  int64_t min_off = 0;
  int64_t max_off = 0;
  auto sizes = t.sizes();
  auto strides = t.strides();
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] <= 1) continue;
    int64_t delta = (sizes[i] - 1) * strides[i];
    if (delta < 0) min_off += delta;
    else max_off += delta;
  }
  uintptr_t lo = min_off < 0
      ? base - static_cast<uintptr_t>(-min_off) * elem_u
      : base + static_cast<uintptr_t>(min_off) * elem_u;
  uintptr_t hi = base + static_cast<uintptr_t>(max_off + 1) * elem_u;
  out = ByteSpan{name, lo, hi, t.get_device(), is_mut};
  return true;
}

inline void check_disjoint_spans(const ByteSpan *spans, size_t n_spans) {
  for (size_t i = 0; i < n_spans; ++i) {
    if (!spans[i].is_mut) continue;
    const auto &m = spans[i];
    for (size_t j = 0; j < n_spans; ++j) {
      if (i == j) continue;
      const auto &o = spans[j];
      if (m.dev != o.dev) continue;
      ASSERT_CHECK(m.hi <= o.lo || o.hi <= m.lo,
                   "Buffer aliasing forbidden: mutable ", m.name, " overlaps ", o.name);
    }
  }
}

inline int64_t ws_max_out_rows(int64_t y_stride) {
  int64_t ldc_int4 = y_stride / kWsAlignRows;
  if (ldc_int4 <= 0) return static_cast<int64_t>(kUint32Max);
  return std::max<int64_t>(0, static_cast<int64_t>(kUint32Max / static_cast<uint64_t>(ldc_int4)) - 1);
}

inline Tensor call_gguf_exact_fallback(
    const Tensor &x,
    const Tensor &wire,
    const std::optional<Tensor> &dscale,
    const std::optional<Tensor> &bias,
    const std::optional<Tensor> &locks,
    int64_t fmt_id,
    int64_t prefill_mode_id,
    int64_t allow_scratch_mode,
    int64_t valid_n,
    int64_t workspace_slot,
    const std::optional<Tensor> &out) {
#if USE_TORCH_STABLE_API
  // Allocation-free noexcept RAII guard releases any already-constructed StableIValue owning
  // handles if a subsequent `from(...)` throws; disarmed immediately before `torch_call_dispatcher`,
  // which takes ownership of all stack arguments on both normal return and exception.
  struct StableStackGuard {
    std::array<StableIValue, 11> stack{};
    int filled = 0;
    bool has_out = false;
    bool active = true;

    static void free_tensor_slot(StableIValue v) noexcept {
      auto ath = torch::stable::detail::to<AtenTensorHandle>(v);
      if (ath != nullptr) {
        (void)aoti_torch_delete_tensor_object(ath);
      }
    }

    static void free_opt_tensor_slot(StableIValue v) noexcept {
      auto *ptr = torch::stable::detail::to<StableIValue *>(v);
      if (ptr == nullptr) return;
      free_tensor_slot(*ptr);
#if defined(TORCH_VERSION_2_13_0) && TORCH_FEATURE_VERSION >= TORCH_VERSION_2_13_0
      (void)torch_delete_stable_ivalue(ptr);
#else
      delete ptr;
#endif
    }

    ~StableStackGuard() noexcept {
      if (!active) return;
      if (has_out) free_tensor_slot(stack[10]);
      if (filled > 4) free_opt_tensor_slot(stack[4]);
      if (filled > 3) free_opt_tensor_slot(stack[3]);
      if (filled > 2) free_opt_tensor_slot(stack[2]);
      if (filled > 1) free_tensor_slot(stack[1]);
      if (filled > 0) free_tensor_slot(stack[0]);
    }
  } g;

  g.stack[0] = torch::stable::detail::from(x);
  g.filled = 1;
  g.stack[1] = torch::stable::detail::from(wire);
  g.filled = 2;
  g.stack[2] = torch::stable::detail::from(dscale);
  g.filled = 3;
  g.stack[3] = torch::stable::detail::from(bias);
  g.filled = 4;
  g.stack[4] = torch::stable::detail::from(locks);
  g.filled = 5;
  g.stack[5] = torch::stable::detail::from(fmt_id);
  g.stack[6] = torch::stable::detail::from(prefill_mode_id);
  g.stack[7] = torch::stable::detail::from(allow_scratch_mode);
  g.stack[8] = torch::stable::detail::from(valid_n);
  g.stack[9] = torch::stable::detail::from(workspace_slot);

  if (out.has_value()) {
    g.stack[10] = torch::stable::detail::from(out.value());
    g.has_out = true;
    g.active = false;
    TORCH_ERROR_CODE_CHECK(
        torch_call_dispatcher("ora_vllm::_gguf_exact_dense_fallback_out", "", g.stack.data(), TORCH_ABI_VERSION));
    return out.value();
  }
  g.active = false;
  TORCH_ERROR_CODE_CHECK(
      torch_call_dispatcher("ora_vllm::_gguf_exact_dense_fallback", "", g.stack.data(), TORCH_ABI_VERSION));
  return torch::stable::detail::to<Tensor>(g.stack[0]);
#else
  if (out.has_value()) {
    static const auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("ora_vllm::_gguf_exact_dense_fallback_out", "")
        .typed<void(
            Tensor, Tensor, std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
            int64_t, int64_t, int64_t, int64_t, int64_t, Tensor)>();
    op.call(x, wire, dscale, bias, locks, fmt_id, prefill_mode_id, allow_scratch_mode, valid_n, workspace_slot, out.value());
    return out.value();
  }
  static const auto op = c10::Dispatcher::singleton()
      .findSchemaOrThrow("ora_vllm::_gguf_exact_dense_fallback", "")
      .typed<Tensor(
          Tensor, Tensor, std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
          int64_t, int64_t, int64_t, int64_t, int64_t)>();
  return op.call(x, wire, dscale, bias, locks, fmt_id, prefill_mode_id, allow_scratch_mode, valid_n, workspace_slot);
#endif
}

inline void call_upstream_humming_launch_out(
    const Tensor &configs_cpu,
    const Tensor &a,
    const Tensor &b,
    const Tensor &bs,
    const std::optional<Tensor> &as_,
    const Tensor &c,
    const Tensor &locks) {
  std::optional<Tensor> none_t = std::nullopt;
  int64_t top_k = 1;
  int64_t valid_shape_m = 0;
  bool should_check_tensor = true;
#if USE_TORCH_STABLE_API
  struct HummingStackGuard {
    std::array<StableIValue, 18> stack{};
    int filled = 0;
    bool active = true;

    static void free_tensor_slot(StableIValue sv) noexcept {
      (void)torch::stable::detail::to<Tensor>(sv);
    }
    static void free_opt_tensor_slot(StableIValue sv) noexcept {
      (void)torch::stable::detail::to<std::optional<Tensor>>(sv);
    }

    ~HummingStackGuard() noexcept {
      if (!active) return;
      if (filled > 14) free_tensor_slot(stack[14]);
      if (filled > 13) free_opt_tensor_slot(stack[13]);
      if (filled > 12) free_opt_tensor_slot(stack[12]);
      if (filled > 11) free_opt_tensor_slot(stack[11]);
      if (filled > 10) free_opt_tensor_slot(stack[10]);
      if (filled > 9) free_tensor_slot(stack[9]);
      if (filled > 8) free_opt_tensor_slot(stack[8]);
      if (filled > 7) free_opt_tensor_slot(stack[7]);
      if (filled > 6) free_opt_tensor_slot(stack[6]);
      if (filled > 5) free_opt_tensor_slot(stack[5]);
      if (filled > 4) free_opt_tensor_slot(stack[4]);
      if (filled > 3) free_tensor_slot(stack[3]);
      if (filled > 2) free_tensor_slot(stack[2]);
      if (filled > 1) free_tensor_slot(stack[1]);
      if (filled > 0) free_tensor_slot(stack[0]);
    }
  } g;

  g.stack[0] = torch::stable::detail::from(configs_cpu); g.filled = 1;
  g.stack[1] = torch::stable::detail::from(a);           g.filled = 2;
  g.stack[2] = torch::stable::detail::from(b);           g.filled = 3;
  g.stack[3] = torch::stable::detail::from(bs);          g.filled = 4;
  g.stack[4] = torch::stable::detail::from(none_t);      g.filled = 5;
  g.stack[5] = torch::stable::detail::from(as_);         g.filled = 6;
  g.stack[6] = torch::stable::detail::from(none_t);      g.filled = 7;
  g.stack[7] = torch::stable::detail::from(none_t);      g.filled = 8;
  g.stack[8] = torch::stable::detail::from(none_t);      g.filled = 9;
  g.stack[9] = torch::stable::detail::from(c);           g.filled = 10;
  g.stack[10] = torch::stable::detail::from(none_t);     g.filled = 11;
  g.stack[11] = torch::stable::detail::from(none_t);     g.filled = 12;
  g.stack[12] = torch::stable::detail::from(none_t);     g.filled = 13;
  g.stack[13] = torch::stable::detail::from(none_t);     g.filled = 14;
  g.stack[14] = torch::stable::detail::from(locks);      g.filled = 15;
  g.stack[15] = torch::stable::detail::from(top_k);      g.filled = 16;
  g.stack[16] = torch::stable::detail::from(valid_shape_m); g.filled = 17;
  g.stack[17] = torch::stable::detail::from(should_check_tensor); g.filled = 18;
  g.active = false;
  TORCH_ERROR_CODE_CHECK(
      torch_call_dispatcher("humming::launch_kernel", "out", g.stack.data(), TORCH_ABI_VERSION));
#else
  static const auto op = c10::Dispatcher::singleton()
      .findSchemaOrThrow("humming::launch_kernel", "out")
      .typed<void(
          Tensor, Tensor, Tensor, Tensor,
          std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
          std::optional<Tensor>, std::optional<Tensor>, Tensor,
          std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
          std::optional<Tensor>, Tensor, int64_t, int64_t, bool)>();
  op.call(
      configs_cpu, a, b, bs, none_t, as_, none_t, none_t, none_t, c,
      none_t, none_t, none_t, none_t, locks, top_k, valid_shape_m, should_check_tensor);
#endif
}

inline bool is_aligned_contiguous_2d_view(const Tensor &x, int64_t &m_out, int64_t &k_out) {
  int64_t ndim = x.dim();
  if (ndim < 2 || !x.is_cuda() || x.scalar_type() != ScalarType::BFloat16 || !x.is_contiguous()) {
    return false;
  }
  k_out = x.size(ndim - 1);
  if (k_out <= 0 || k_out % kChunkK != 0) return false;
  m_out = x.numel() / k_out;
  if (m_out < 0 || static_cast<uint64_t>(m_out) > kUint32Max) return false;
  if (x.numel() > 0 && (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15U) != 0) return false;
  return true;
}

inline Tensor allocate_output_pair(const Tensor &x, int64_t m, int64_t eff_valid_n, Tensor &y2_out) {
  int64_t y_shape[2] = {m, eff_valid_n};
  y2_out = torch_empty(IntArrayRef(y_shape, 2), ScalarType::BFloat16, x.device());
  if (x.dim() == 2) return y2_out;
  auto xs = x.sizes();
  std::vector<int64_t> out_dims(xs.begin(), xs.end());
  out_dims.back() = eff_valid_n;
  return torch_view_shape(y2_out, IntArrayRef(out_dims.data(), out_dims.size()));
}

inline void run_disjoint_checks(
    const Tensor &x,
    const Tensor &wire,
    const std::optional<Tensor> &dscale,
    const std::optional<Tensor> &lut,
    const std::optional<Tensor> &bias,
    const Tensor &y2,
    const std::optional<Tensor> &locks) {
  ByteSpan spans[7];
  size_t n_spans = 0;
  auto push = [&](const char *nm, const Tensor &t, bool is_mut) {
    if (make_byte_span(nm, t, is_mut, spans[n_spans])) ++n_spans;
  };
  push("x", x, false);
  push("wire", wire, false);
  if (dscale.has_value()) push("dscale", dscale.value(), false);
  if (lut.has_value()) push("table", lut.value(), false);
  if (bias.has_value()) push("bias", bias.value(), false);
  push("y", y2, true);
  if (locks.has_value()) push("split_counters", locks.value(), true);
  check_disjoint_spans(spans, n_spans);
}

inline Tensor launch_gguf_exact_dense_impl(
    const Tensor &x,
    const Tensor &wire,
    const std::optional<Tensor> &dscale,
    const std::optional<Tensor> &bias,
    const std::optional<Tensor> &locks,
    int64_t fmt_id,
    int64_t prefill_mode_id,
    int64_t allow_scratch_mode,
    int64_t valid_n,
    int64_t workspace_slot,
    const std::optional<Tensor> &out_) {
  ASSERT_CHECK(fmt_id >= 0 && fmt_id < kNumFormats, "invalid exact_wire fmt_id: ", fmt_id);
  ASSERT_CHECK(prefill_mode_id >= 0 && prefill_mode_id < kNumPrefillModes,
               "invalid exact_wire prefill_mode_id: ", prefill_mode_id);

  int64_t m = 0;
  int64_t shape_k = 0;
  if (!is_aligned_contiguous_2d_view(x, m, shape_k) ||
      wire.dim() != 3 || !wire.is_cuda() || wire.scalar_type() != ScalarType::Int || !wire.is_contiguous()) {
    return call_gguf_exact_fallback(
        x, wire, dscale, bias, locks, fmt_id, prefill_mode_id, allow_scratch_mode, valid_n, workspace_slot, out_);
  }

  int64_t dev = x.get_device();
  int64_t rb = wire.size(0);
  int64_t wire_n = rb * kRows;
  int64_t eff_valid_n = valid_n > 0 ? valid_n : wire_n;
  bool eff_allow_scratch = resolve_allow_scratch_env(allow_scratch_mode);

  std::shared_ptr<const DenseExactPlan> plan;
  {
    DensePlanKey key{dev, fmt_id, wire_n, shape_k, eff_valid_n, bias.has_value(), prefill_mode_id, eff_allow_scratch};
    std::shared_lock lock(g_dense_plan_mutex);
    auto it = g_dense_exact_plans.find(key);
    if (it != g_dense_exact_plans.end()) plan = it->second;
  }
  if (!plan) {
    return call_gguf_exact_fallback(
        x, wire, dscale, bias, locks, fmt_id, prefill_mode_id, allow_scratch_mode, valid_n, workspace_slot, out_);
  }

  // Validate wire, dscale, bias, locks on the live call.
  ASSERT_CHECK(wire.get_device() == dev, "wire device mismatch");
  ASSERT_CHECK((reinterpret_cast<uintptr_t>(wire.data_ptr()) & 15U) == 0,
               "wire must be 16-byte aligned");
  int64_t kb = shape_k / kChunkK;
  ASSERT_CHECK(rb > 0 && wire.size(1) == kb && wire.size(2) == plan->fmt_words * kRows,
               "wire shape mismatch for fmt_id=", fmt_id);
  if (plan->fmt_has_dscale) {
    ASSERT_CHECK(dscale.has_value() && dscale->is_cuda() && dscale->get_device() == dev &&
                     dscale->scalar_type() == ScalarType::Half && dscale->is_contiguous() &&
                     dscale->dim() == 3 && dscale->size(0) == rb && dscale->size(1) == kb &&
                     dscale->size(2) == kRows &&
                     (reinterpret_cast<uintptr_t>(dscale->data_ptr()) & 15U) == 0,
                 "expected 16B-aligned contiguous fp16 dscale");
  } else {
    ASSERT_CHECK(!dscale.has_value(), "dscale must be None");
  }
  if (bias.has_value()) {
    ASSERT_CHECK(bias->is_cuda() && bias->get_device() == dev &&
                     bias->scalar_type() == ScalarType::BFloat16 && bias->is_contiguous() &&
                     bias->dim() == 1 && bias->size(0) == eff_valid_n,
                 "bias must be contiguous 1D bf16 (", eff_valid_n, ",)");
  }
  if (locks.has_value()) {
    ASSERT_CHECK(locks->is_cuda() && locks->get_device() == dev &&
                     locks->scalar_type() == ScalarType::Int && locks->is_contiguous() &&
                     locks->dim() == 1 &&
                     (locks->numel() == 0 || (reinterpret_cast<uintptr_t>(locks->data_ptr()) & 3U) == 0),
                 "dense split_counters must be a 4B-aligned 1D contiguous int32 CUDA tensor");
  }

  // Validate caller-provided `out` before route selection (no allocation yet when out is absent).
  Tensor y_ret;
  Tensor y2;
  if (out_.has_value()) {
    y_ret = out_.value();
    if (y_ret.dim() == 2) {
      y2 = y_ret;
    } else if (y_ret.is_contiguous() && y_ret.numel() == m * eff_valid_n) {
      int64_t y_shape[2] = {m, eff_valid_n};
      y2 = torch_view_shape(y_ret, IntArrayRef(y_shape, 2));
    } else {
      return call_gguf_exact_fallback(
          x, wire, dscale, bias, locks, fmt_id, prefill_mode_id, allow_scratch_mode, valid_n, workspace_slot, out_);
    }
    ASSERT_CHECK(y2.is_cuda() && y2.get_device() == dev && y2.scalar_type() == ScalarType::BFloat16 &&
                     y2.dim() == 2 && y2.size(0) == m && y2.size(1) == eff_valid_n &&
                     y2.stride(1) == 1 && y2.stride(0) >= eff_valid_n &&
                     static_cast<uint64_t>(y2.stride(0)) <= kUint32Max,
                 "y must be 2D bf16 (", m, ", ", eff_valid_n, ") with unit inner stride");
  }

  // Match Python fused path: m == 0 returns after operand/layout/device/locks validation.
  if (m == 0) {
    if (!out_.has_value()) {
      y_ret = allocate_output_pair(x, 0, eff_valid_n, y2);
    }
    return y_ret;
  }

  // Select route BEFORE allocating output on functional calls so fallbacks never hold two outputs.
  const bool want_ws_i8 = plan->has_ws_i8 && m >= plan->ws_min_m;
  if (want_ws_i8) {
    int64_t y_stride_check = out_.has_value() ? y2.stride(0) : eff_valid_n;
    bool y_ptr_unaligned = out_.has_value() && ((reinterpret_cast<uintptr_t>(y2.data_ptr()) & 15U) != 0);
    if (bias.has_value() ||
        (y_stride_check % kWsAlignRows) != 0 ||
        y_ptr_unaligned ||
        ws_max_out_rows(y_stride_check) < kWsMinOutChunkRows) {
      return call_gguf_exact_fallback(
          x, wire, dscale, bias, locks, fmt_id, prefill_mode_id, allow_scratch_mode, valid_n, workspace_slot, out_);
    }

    if (!out_.has_value()) {
      y_ret = allocate_output_pair(x, m, eff_valid_n, y2);
    }
    run_disjoint_checks(x, wire, dscale, plan->lut, bias, y2, locks);

    int64_t y_stride = y2.stride(0);
    DeviceContextGuard ctx_guard(dev);
    uint64_t ctx_id = get_context_id(ctx_guard.context());
    CUstream stream = get_current_cuda_stream(dev);

    Tensor eff_locks;
    bool locks_allocated = false;
    if (locks.has_value() && locks->numel() >= plan->ws_locks_numel &&
        (reinterpret_cast<uintptr_t>(locks->data_ptr()) & 15U) == 0) {
      eff_locks = locks.value();
    } else {
      int64_t lshape[1] = {plan->ws_locks_numel};
      eff_locks = torch_empty(IntArrayRef(lshape, 1), ScalarType::Int, x.device());
      torch_zero_(eff_locks);
      locks_allocated = true;
    }

    int64_t max_valid_panel_n = 0;
    for (const auto &p : plan->ws_panels) {
      if (p.valid_panel_n > max_valid_panel_n) max_valid_panel_n = p.valid_panel_n;
    }
    const bool needs_y_stage = !(
        plan->ws_panels.size() == 1 && plan->ws_panels[0].valid_panel_n == eff_valid_n &&
        y2.is_contiguous() && eff_valid_n == y2.size(1));
    int64_t locks_bytes = locks_allocated ? plan->ws_locks_numel * 4 : 0;
    int64_t act_cap = kWsActCapBytes - kWsAllocatorHeadroom - locks_bytes;
    int64_t row_bytes = shape_k + (shape_k / kWsGroup) * 4 + (needs_y_stage ? max_valid_panel_n * 2 : 0);
    int64_t max_rows = std::min(act_cap / row_bytes, ws_max_out_rows(y_stride));
    ASSERT_CHECK(max_rows >= 1, "cannot chunk int8 rows for shape_k=", shape_k, ", y_stride=", y_stride);
    int64_t num_chunks = (m + max_rows - 1) / max_rows;
    int64_t max_cm = (m + num_chunks - 1) / num_chunks;

    int64_t k_groups = shape_k / kWsGroup;
    int64_t scratch_shape[1] = {plan->ws_scratch_bytes};
    Tensor scratch = torch_empty(IntArrayRef(scratch_shape, 1), ScalarType::Byte, x.device());
    int64_t xc_shape[2] = {max_cm, shape_k};
    int64_t xs_shape[2] = {max_cm, k_groups};
    Tensor x_codes = torch_empty(IntArrayRef(xc_shape, 2), ScalarType::Char, x.device());
    Tensor x_scales = torch_empty(IntArrayRef(xs_shape, 2), ScalarType::Float, x.device());
    Tensor y_stage_buf;
    if (needs_y_stage) {
      int64_t ys_shape[1] = {max_cm * max_valid_panel_n};
      y_stage_buf = torch_empty(IntArrayRef(ys_shape, 1), ScalarType::BFloat16, x.device());
    }

    const bool same_ctx = (ctx_id == plan->cached_ctx_id);
    CUfunction act_func = same_ctx
        ? plan->cached_ws_act_func
        : get_or_load_raw_kernel(plan->ws_act_kernel_id, ctx_id);
    uint32_t act_warps = plan->ws_act_block_threads / 32U;

    struct BorrowedWeight {
      int64_t panel_n;
      int64_t code_rows;
      Tensor codes;
      Tensor scales;
    };
    std::vector<BorrowedWeight> weight_views;
    weight_views.reserve(plan->ws_panels.size());
    uint8_t *scratch_base = static_cast<uint8_t *>(scratch.data_ptr());
    auto get_weight_view = [&](int64_t panel_n, int64_t code_rows) -> const BorrowedWeight & {
      for (const auto &v : weight_views) {
        if (v.panel_n == panel_n && v.code_rows == code_rows) return v;
      }
      int64_t code_bytes = code_rows * shape_k;
      int64_t c_sizes[2] = {code_rows, shape_k / 4};
      int64_t c_strides[2] = {shape_k / 4, 1};
      int64_t s_sizes[2] = {k_groups, panel_n};
      int64_t s_strides[2] = {panel_n, 1};
      Tensor codes = make_tensor_from_blob(
          scratch_base, IntArrayRef(c_sizes, 2), IntArrayRef(c_strides, 2), x.device(), ScalarType::Int);
      Tensor scales = make_tensor_from_blob(
          scratch_base + code_bytes, IntArrayRef(s_sizes, 2), IntArrayRef(s_strides, 2), x.device(), ScalarType::BFloat16);
      weight_views.push_back(BorrowedWeight{panel_n, code_rows, std::move(codes), std::move(scales)});
      return weight_views.back();
    };

    void *wire_ptr = wire.data_ptr();
    void *dscale_ptr = dscale.has_value() ? dscale->data_ptr() : nullptr;
    void *table_ptr = plan->lut.has_value() ? plan->lut->data_ptr() : nullptr;
    uint8_t *x_base = static_cast<uint8_t *>(x.data_ptr());
    bool single_chunk = (num_chunks == 1);
    bool single_full_panel =
        single_chunk && plan->ws_panels.size() == 1 && plan->ws_panels[0].valid_panel_n == eff_valid_n;

    for (int64_t ci = 0; ci < num_chunks; ++ci) {
      int64_t start = m * ci / num_chunks;
      int64_t stop = m * (ci + 1) / num_chunks;
      int64_t cm = stop - start;

      Tensor chunk_codes = single_chunk ? x_codes : torch_narrow(x_codes, 0, 0, cm);
      Tensor chunk_scales = single_chunk ? x_scales : torch_narrow(x_scales, 0, 0, cm);
      void *x_chunk_ptr = x_base + static_cast<size_t>(start) * static_cast<size_t>(shape_k) * 2U;
      void *xc_ptr = chunk_codes.data_ptr();
      void *xs_ptr = chunk_scales.data_ptr();
      size_t groups = static_cast<size_t>(cm) * static_cast<size_t>(k_groups);
      void *act_args[] = {&x_chunk_ptr, &xc_ptr, &xs_ptr, &groups};
      uint32_t act_grid_x = static_cast<uint32_t>((groups + act_warps - 1) / act_warps);
      // Non-PDL quantize orders cleanly after the previous chunk's last GEMM.
      launch_raw_cu(act_func, act_args, act_grid_x, 1, 1, plan->ws_act_block_threads, 0, stream, false);

      Tensor y_rows = single_chunk ? y2 : torch_narrow(y2, 0, start, cm);
      for (size_t pi = 0; pi < plan->ws_panels.size(); ++pi) {
        const auto &panel = plan->ws_panels[pi];
        const auto &wv = get_weight_view(panel.panel_n, panel.code_rows);
        CUfunction dq_func = same_ctx
            ? panel.cached_dq_func
            : get_or_load_raw_kernel(panel.dq_kernel_id, ctx_id);
        void *w_codes_ptr = wv.codes.data_ptr();
        void *w_scales_ptr = wv.scales.data_ptr();
        uint32_t row_off_blk = static_cast<uint32_t>(panel.row_offset / kRows);
        uint32_t panel_n_u32 = static_cast<uint32_t>(panel.panel_n);
        uint32_t code_rows_u32 = static_cast<uint32_t>(panel.code_rows);
        uint32_t valid_pn_u32 = static_cast<uint32_t>(panel.valid_panel_n);
        void *dq_args[] = {
            &wire_ptr,
            &dscale_ptr,
            &table_ptr,
            &w_codes_ptr,
            &w_scales_ptr,
            &row_off_blk,
            &panel_n_u32,
            &code_rows_u32,
            &valid_pn_u32,
        };
        launch_raw_cu(
            dq_func,
            dq_args,
            static_cast<uint32_t>(panel.panel_n / kRows),
            static_cast<uint32_t>(kb),
            1,
            panel.dq_block_threads,
            panel.dq_smem,
            stream,
            plan->use_pdl);

        // Unmodified upstream humming-kernels==0.1.19 requires contiguous c.
        // Fast path: single full panel into contiguous y2 writes directly with zero copy.
        // Multi-panel or strided y2: stage into a bounded contiguous panel buffer and copy via cuMemcpy2DAsync.
        const bool direct_write =
            (single_full_panel && y_rows.is_contiguous() && panel.valid_panel_n == y_rows.size(1));
        if (direct_write) {
          call_upstream_humming_launch_out(
              panel.gemm_configs_cpu, chunk_codes, wv.codes, wv.scales, chunk_scales, y_rows, eff_locks);
        } else {
          int64_t yt_shape[2] = {cm, panel.valid_panel_n};
          Tensor y_tmp = torch_view_shape(
              torch_narrow(y_stage_buf, 0, 0, cm * panel.valid_panel_n), IntArrayRef(yt_shape, 2));
          call_upstream_humming_launch_out(
              panel.gemm_configs_cpu, chunk_codes, wv.codes, wv.scales, chunk_scales, y_tmp, eff_locks);
          CUDA_MEMCPY2D cp = {};
          cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
          cp.srcDevice = reinterpret_cast<CUdeviceptr>(y_tmp.data_ptr());
          cp.srcPitch = static_cast<size_t>(panel.valid_panel_n) * 2U;
          cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
          cp.dstDevice = reinterpret_cast<CUdeviceptr>(
              static_cast<uint8_t *>(y_rows.data_ptr()) + static_cast<size_t>(panel.row_offset) * 2U);
          cp.dstPitch = static_cast<size_t>(y_stride) * 2U;
          cp.WidthInBytes = static_cast<size_t>(panel.valid_panel_n) * 2U;
          cp.Height = static_cast<size_t>(cm);
          check_curesult(cuMemcpy2DAsync(&cp, stream), "cuMemcpy2DAsync");
        }
      }
    }
    return y_ret;
  }

  // Branch 2: Fused dense exact_wire decode / BF16 prefill (strictly bounded intervals).
  const DenseExactInterval *chosen = nullptr;
  for (const auto &iv : plan->dense_intervals) {
    if (m > iv.min_m && m <= iv.max_m) {
      chosen = &iv;
      break;
    }
  }
  if (chosen == nullptr || (chosen->split_k > 1 && !locks.has_value())) {
    return call_gguf_exact_fallback(
        x, wire, dscale, bias, locks, fmt_id, prefill_mode_id, allow_scratch_mode, valid_n, workspace_slot, out_);
  }

  if (chosen->split_k > 1) {
    ASSERT_CHECK(workspace_slot >= 0, "workspace_slot must be >= 0, got ", workspace_slot);
  }

  int64_t grid_x = wire_n / chosen->tile_n;
  int64_t grid_y = chosen->split_k;
  int64_t grid_z = (m + chosen->kT - 1) / chosen->kT;
  int64_t num_tiles = grid_x * grid_z;

  if (!out_.has_value()) {
    y_ret = allocate_output_pair(x, m, eff_valid_n, y2);
  }
  run_disjoint_checks(x, wire, dscale, plan->lut, bias, y2, locks);

  std::optional<Tensor> split_partials;
  void *partials_ptr = nullptr;
  void *counters_ptr = nullptr;
  if (chosen->split_k > 1) {
    int64_t need_floats = num_tiles * chosen->split_k * chosen->kT * chosen->tile_n;
    ASSERT_CHECK(num_tiles > 0 && num_tiles <= plan->max_split_counters &&
                     need_floats > 0 && need_floats <= plan->max_split_partials,
                 "dense split_partials/split_counters request exceeds device capacity");
    ASSERT_CHECK(locks->numel() >= num_tiles,
                 "dense split_counters need >= ", num_tiles, " contiguous int32");
    int64_t p_shape[1] = {need_floats};
    split_partials = torch_empty(IntArrayRef(p_shape, 1), ScalarType::Float, x.device());
    partials_ptr = split_partials->data_ptr();
    counters_ptr = locks->data_ptr();
  }

  DeviceContextGuard ctx_guard(dev);
  uint64_t ctx_id = get_context_id(ctx_guard.context());
  CUfunction func = (ctx_id == plan->cached_ctx_id)
      ? chosen->cached_func
      : get_or_load_raw_kernel(chosen->raw_kernel_id, ctx_id);
  CUstream stream = get_current_cuda_stream(dev);

  int64_t y_stride = y2.stride(0);
  void *x_ptr = x.data_ptr();
  void *wire_ptr = wire.data_ptr();
  void *dscale_ptr = dscale.has_value() ? dscale->data_ptr() : nullptr;
  void *table_ptr = plan->lut.has_value() ? plan->lut->data_ptr() : nullptr;
  void *bias_ptr = bias.has_value() ? bias->data_ptr() : nullptr;
  void *y_ptr = y2.data_ptr();
  uint32_t m_u32 = static_cast<uint32_t>(m);
  uint32_t valid_n_u32 = static_cast<uint32_t>(eff_valid_n);
  uint32_t y_stride_u32 = static_cast<uint32_t>(y_stride);
  void *args[] = {
      &x_ptr,
      &wire_ptr,
      &dscale_ptr,
      &table_ptr,
      &bias_ptr,
      &y_ptr,
      &partials_ptr,
      &counters_ptr,
      &m_u32,
      &valid_n_u32,
      &y_stride_u32,
  };
  launch_raw_cu(
      func,
      args,
      static_cast<uint32_t>(grid_x),
      static_cast<uint32_t>(grid_y),
      static_cast<uint32_t>(grid_z),
      chosen->block_threads,
      chosen->dynamic_smem,
      stream,
      plan->use_pdl);
  return y_ret;
}

inline Tensor launch_gguf_exact_dense(
    Tensor x,
    Tensor wire,
    std::optional<Tensor> dscale,
    std::optional<Tensor> bias,
    std::optional<Tensor> locks,
    int64_t fmt_id,
    int64_t prefill_mode_id,
    int64_t allow_scratch_mode,
    int64_t valid_n,
    int64_t workspace_slot) {
  return launch_gguf_exact_dense_impl(
      x, wire, dscale, bias, locks, fmt_id, prefill_mode_id, allow_scratch_mode, valid_n, workspace_slot, std::nullopt);
}

inline void launch_gguf_exact_dense_out(
    Tensor x,
    Tensor wire,
    std::optional<Tensor> dscale,
    std::optional<Tensor> bias,
    std::optional<Tensor> locks,
    int64_t fmt_id,
    int64_t prefill_mode_id,
    int64_t allow_scratch_mode,
    int64_t valid_n,
    int64_t workspace_slot,
    Tensor out) {
  (void)launch_gguf_exact_dense_impl(
      x, wire, dscale, bias, locks, fmt_id, prefill_mode_id, allow_scratch_mode, valid_n, workspace_slot, out);
}

inline void launch_gguf_exact_dense_out_meta(
    Tensor x,
    Tensor wire,
    std::optional<Tensor> dscale,
    std::optional<Tensor> bias,
    std::optional<Tensor> locks,
    int64_t fmt_id,
    int64_t prefill_mode_id,
    int64_t,
    int64_t,
    int64_t,
    Tensor out) {
  ASSERT_CHECK(fmt_id >= 0 && fmt_id < kNumFormats, "invalid exact_wire fmt_id: ", fmt_id);
  ASSERT_CHECK(prefill_mode_id >= 0 && prefill_mode_id < kNumPrefillModes,
               "invalid exact_wire prefill_mode_id: ", prefill_mode_id);
  auto check_meta = [](const Tensor &t, const char *name) {
    ASSERT_CHECK(t.device().type() == DeviceType::Meta,
                 "launch_gguf_exact_dense.out Meta dispatch does not accept non-Meta ", name);
  };
  check_meta(x, "x");
  check_meta(wire, "wire");
  check_meta(out, "out");
  if (dscale.has_value()) check_meta(dscale.value(), "dscale");
  if (bias.has_value()) check_meta(bias.value(), "bias");
  if (locks.has_value()) check_meta(locks.value(), "locks");
}

}  // namespace exact_wire

#undef HUMMING_EXACT_WIRE_HIDDEN
