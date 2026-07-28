"""
Benchmark script for EMGCrossFormer: FLOPs, Memory, and Latency.
Usage:
    python benchmark_model.py --model EMGCrossFormer
    python benchmark_model.py --model EMGCrossFormerMK
"""
import argparse
import time
import tracemalloc
import yaml
import torch
import numpy as np
from fvcore.nn import FlopCountAnalysis, parameter_count

from src.models.crossformer import EMGCrossFormer
from src.models.crossformermk import EMGCrossFormerMK

# change this to set a different input shape for benchmarking
CONFIG_PATH = "configs/model.yaml"


# --------------- Custom FLOPs handlers for unsupported ops ---------------
# NOTE: fvcore handlers receive JIT Value objects, use .type().sizes() for shapes.

def _get_shape(val):
    return val.type().sizes()


def _conv_mode_flop_handler(inputs, outputs):
    """Handle aten::_convolution_mode (used by Conv1d with padding='same')."""
    out_shape = _get_shape(outputs[0])
    w_shape = _get_shape(inputs[1])
    batch, out_channels, out_length = out_shape
    _, in_channels_per_group, kernel_size = w_shape
    flops = batch * out_channels * out_length * in_channels_per_group * kernel_size * 2
    return flops


def _sdpa_flop_handler(inputs, outputs):
    """Handle aten::scaled_dot_product_attention."""
    q_shape = _get_shape(inputs[0])  # [B, nheads, seq_q, d_k]
    k_shape = _get_shape(inputs[1])  # [B, nheads, seq_k, d_k]
    B, H, Sq, D = q_shape
    Sk = k_shape[2]
    flops = B * H * (Sq * D * Sk * 2 + Sq * Sk * D * 2)
    return flops


def _avg_pool1d_flop_handler(inputs, outputs):
    """Handle aten::avg_pool1d."""
    try:
        out_shape = _get_shape(outputs[0])
        out_numel = 1
        for s in out_shape:
            out_numel *= s
    except Exception:
        out_numel = 0
    # Best-effort to get kernel_size; fall back to 2 (config default)
    kernel_size = 2
    try:
        v = inputs[1].toIValue()
        if isinstance(v, (list, tuple)) and len(v) > 0:
            kernel_size = v[0]
        elif isinstance(v, int):
            kernel_size = v
    except Exception:
        pass
    return out_numel * kernel_size


def _elementwise_flop_handler(inputs, outputs):
    """Handle elementwise ops: add, mul, silu, elu, leaky_relu, etc."""
    try:
        out_shape = _get_shape(outputs[0])
        numel = 1
        for s in out_shape:
            numel *= s
        return numel
    except Exception:
        return 0


CUSTOM_OPS = {
    "aten::_convolution_mode": _conv_mode_flop_handler,
    "aten::scaled_dot_product_attention": _sdpa_flop_handler,
    "aten::avg_pool1d": _avg_pool1d_flop_handler,
    "aten::elu": _elementwise_flop_handler,
    "aten::silu": _elementwise_flop_handler,
    "aten::leaky_relu": _elementwise_flop_handler,
    "aten::add": _elementwise_flop_handler,
    "aten::add_": _elementwise_flop_handler,
    "aten::mul": _elementwise_flop_handler,
    "aten::div": _elementwise_flop_handler,
    # max_pool2d: one comparison per kernel element per output element
    "aten::max_pool2d": _avg_pool1d_flop_handler,  # same logic: out_numel * kernel_size
    "aten::adaptive_max_pool2d": _elementwise_flop_handler,
    # zero-flop ops (reshaping, padding, dropout)
    "aten::pad": lambda inputs, outputs: 0,
    "aten::unflatten": lambda inputs, outputs: 0,
    "aten::feature_dropout": lambda inputs, outputs: 0,
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_WARMUP = 100
N_RUNS = 1000


MODEL_CLASSES = {
    "EMGCrossFormer": EMGCrossFormer,
    "EMGCrossFormerMK": EMGCrossFormerMK,
}


def load_model(config_path: str, model_name: str = "EMGCrossFormer"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)[model_name]
    # remove mean_hc / std_hc if present (not needed for benchmark)
    cfg.pop("mean_hc", None)
    cfg.pop("std_hc", None)
    model_cls = MODEL_CLASSES[model_name]
    model = model_cls(**cfg)
    model.eval()
    return model, cfg


def count_parameters(model: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buffers = sum(b.numel() for b in model.buffers())
    # Per-submodule breakdown (direct children)
    per_module = {}
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        if n > 0:
            per_module[name] = n
    return {
        "total_params": total,
        "trainable_params": trainable,
        "buffer_elements": buffers,
        "param_size_MB": total * 4 / 1024**2,  # assuming float32
        "per_module": per_module,
    }


def count_flops(model: torch.nn.Module, x1: torch.Tensor, x2: torch.Tensor) -> dict:
    flops = FlopCountAnalysis(model, (x1, x2))
    flops.set_op_handle(**CUSTOM_OPS)
    flops.unsupported_ops_warnings(True)
    flops.uncalled_modules_warnings(False)
    total = flops.total()
    by_module = flops.by_module()

    # Explicit breakdown by direct children of the model
    children_flops = {}
    for name, _ in model.named_children():
        if name in by_module and by_module[name] > 0:
            children_flops[name] = by_module[name]
    # Account for ops not under any child (root-level ops)
    child_sum = sum(children_flops.values())
    if total - child_sum > 0:
        children_flops["<root-level ops>"] = total - child_sum

    return {
        "total_FLOPs": total,
        "total_MFLOPs": total / 1e6,
        "total_GFLOPs": total / 1e9,
        "per_module_FLOPs": {k: v for k, v in sorted(children_flops.items(), key=lambda x: -x[1])},
        "detailed_top15": {k: v for k, v in sorted(by_module.items(), key=lambda x: -x[1])[:15] if v > 0},
    }



def fmt(d, indent=2):
    lines = []
    for k, v in d.items():
        if isinstance(v, dict):
            lines.append(f"{' '*indent}{k}:")
            lines.append(fmt(v, indent + 2))
        elif isinstance(v, float):
            lines.append(f"{' '*indent}{k}: {v:.4f}")
        else:
            lines.append(f"{' '*indent}{k}: {v}")
    return "\n".join(lines)


def measure_latency_and_memory(model, x1, x2, n_warmup=N_WARMUP, n_runs=N_RUNS, device="cuda"):
    """Unified latency + peak memory measurement for a model on a given device."""
    model = model.to(device)
    x1, x2 = x1.to(device), x2.to(device)

    is_cuda = "cuda" in str(device)

    if is_cuda:
        # Warmup
        with torch.no_grad():
            for _ in range(n_warmup):
                model(x1, x2)
            torch.cuda.synchronize(device)

        # Memory
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        with torch.no_grad():
            model(x1, x2)
        torch.cuda.synchronize(device)
        peak_mem_MB = torch.cuda.max_memory_allocated(device) / 1024**2

        # Latency
        times = []
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        with torch.no_grad():
            for _ in range(n_runs):
                start_evt.record()
                model(x1, x2)
                end_evt.record()
                torch.cuda.synchronize(device)
                times.append(start_evt.elapsed_time(end_evt))
    else:
        with torch.no_grad():
            for _ in range(n_warmup):
                model(x1, x2)
            # Measure peak CPU memory via tracemalloc
            tracemalloc.start()
            model(x1, x2)
            _, peak_mem_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mem_MB = peak_mem_bytes / 1024**2

            times = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                model(x1, x2)
                times.append((time.perf_counter() - t0) * 1000)

    arr = np.array(times)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "median_ms": float(np.median(arr)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "peak_memory_MB": peak_mem_MB,
    }


def try_compile_optimized(model, x1, x2, device="cuda"):
    """Attempt optimized compilation. Tries TensorRT first, falls back to torch.compile (inductor)."""
    # --- Attempt 1: TensorRT ---
    # note: leave it here but skipped
    # try:
        # import torch_tensorrt
        # print("  [TRT] Compiling with torch_tensorrt (FP32)...")
        # model_gpu = model.float().to(device)
        # x1_gpu = x1.float().to(device)
        # x2_gpu = x2.float().to(device)
        # 
        # with torch.no_grad():
            # traced = torch.jit.trace(model_gpu, (x1_gpu, x2_gpu))
        # 
        # model_trt = torch_tensorrt.compile(
            # traced,
            # inputs=[
                # torch_tensorrt.Input(shape=x1_gpu.shape, dtype=torch.float32),
                # torch_tensorrt.Input(shape=x2_gpu.shape, dtype=torch.float32),
            # ],
            # enabled_precisions={torch.float32},
        # )
        # with torch.no_grad():
            # model_trt(x1_gpu, x2_gpu)
        # print("  [TRT] Compilation successful.")
        # return model_trt, "TensorRT FP32"
    # except Exception as e:
        # print(f"  [TRT] TensorRT failed: {e}")
    
    # --- torch.compile with inductor ---
    print("  [torch.compile] Compiling with inductor backend...")
    try:
        model_compiled = torch.compile(model.float().to(device), backend="inductor", mode="max-autotune")
        x1_gpu = x1.float().to(device)
        x2_gpu = x2.float().to(device)
        # warmup triggers compilation
        with torch.no_grad():
            for _ in range(3):
                model_compiled(x1_gpu, x2_gpu)
        print("  [torch.compile] Compilation successful (inductor, max-autotune).")
        return model_compiled, "torch.compile (inductor)"
    except Exception as e:
        print(f"  [torch.compile] Failed: {e}")
        return None, None


def generate_report(results: dict, output_path: str):
    """Generate a markdown report with benchmark results."""
    lines = []
    lines.append("# EMGCrossFormer — Computational Benchmark Report\n")
    lines.append(f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"**Device**: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}\n")
    lines.append(f"**PyTorch**: {torch.__version__}\n")
    lines.append("")

    # Parameter table
    lines.append("## 1. Parameter Count\n")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    p = results["parameters"]
    lines.append(f"| Total parameters | {p['total_params']:,} |")
    lines.append(f"| Trainable parameters | {p['trainable_params']:,} |")
    lines.append(f"| Model size (FP32) | {p['param_size_MB']:.2f} MB |")
    lines.append(f"| Model size (FP16) | {p['param_size_MB']/2:.2f} MB |")
    lines.append("")

    # Per-module params
    lines.append("### Per-module parameters\n")
    lines.append("| Module | Parameters | % of total |")
    lines.append("|--------|-----------|-----------|")
    for name, n in sorted(p["per_module"].items(), key=lambda x: -x[1]):
        pct = 100 * n / p["total_params"]
        lines.append(f"| {name} | {n:,} | {pct:.1f}% |")
    lines.append("")

    # FLOPs table
    lines.append("## 2. FLOPs (Floating Point Operations)\n")
    f = results["flops"]
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Total FLOPs | {f['total_FLOPs']:,} |")
    lines.append(f"| Total MFLOPs | {f['total_MFLOPs']:.2f} |")
    lines.append(f"| Total GFLOPs | {f['total_GFLOPs']:.4f} |")
    lines.append("")

    lines.append("### Per-module FLOPs\n")
    lines.append("| Module | FLOPs | % of total |")
    lines.append("|--------|-------|-----------|")
    for name, v in f["per_module_FLOPs"].items():
        pct = 100 * v / f["total_FLOPs"] if f["total_FLOPs"] > 0 else 0
        lines.append(f"| {name} | {v:,} | {pct:.1f}% |")
    lines.append("")

    # Latency & Memory comparison table
    lines.append("## 3. Latency & Memory (Batch=1, Inference)\n")
    lines.append("| Configuration | Mean (ms) | Std (ms) | Median (ms) | Min (ms) | Max (ms) | Peak Mem (MB) |")
    lines.append("|---------------|-----------|----------|-------------|----------|----------|---------------|")
    for config_name, lat in results["latency"].items():
        mem_str = f"{lat['peak_memory_MB']:.2f}" if lat.get("peak_memory_MB") is not None else "N/A"
        lines.append(
            f"| {config_name} | {lat['mean_ms']:.3f} | {lat['std_ms']:.3f} | "
            f"{lat['median_ms']:.3f} | {lat['min_ms']:.3f} | {lat['max_ms']:.3f} | {mem_str} |"
        )
    lines.append("")

    # Speedup summary
    if "FP32 CUDA" in results["latency"] and len(results["latency"]) > 1:
        lines.append("### Speedup vs FP32 CUDA\n")
        lines.append("| Configuration | Speedup |")
        lines.append("|---------------|---------|")
        base = results["latency"]["FP32 CUDA"]["mean_ms"]
        for config_name, lat in results["latency"].items():
            speedup = base / lat["mean_ms"] if lat["mean_ms"] > 0 else 0
            lines.append(f"| {config_name} | {speedup:.2f}x |")
        lines.append("")

    # Notes
    lines.append("## Notes\n")
    lines.append(f"- Warmup iterations: {N_WARMUP}")
    lines.append(f"- Measurement iterations: {N_RUNS}")
    lines.append("- FLOPs counted with custom handlers for Conv1d, SDPA, AvgPool1d, and elementwise ops")
    lines.append("- Unsupported ops with negligible FLOPs: `aten::feature_dropout`, `aten::unflatten`")
    lines.append("")

    report = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(report)
    print(f"\nReport saved to: {output_path}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EMGCrossFormer Computational Benchmark")
    parser.add_argument("--model", type=str, default="EMGCrossFormer",
                        choices=list(MODEL_CLASSES.keys()),
                        help="Model variant to benchmark")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="CUDA device to use (e.g. cuda:0, cuda:2)")
    args = parser.parse_args()
    model_name = args.model
    CUDA_DEVICE = args.device

    print("=" * 60)
    print(f"  {model_name} — Computational Benchmark")
    print("=" * 60)

    model, cfg = load_model(CONFIG_PATH, model_name)
    results = {}

    # Build dummy inputs (batch=1) from config
    # EMGCrossFormer uses input_dimension in encoder args; MK uses same input shapes
    if "input_dimension" in cfg.get("encoder1_args", {}):
        ch1, L1 = cfg["encoder1_args"]["input_dimension"]
        ch2, L2 = cfg["encoder2_args"]["input_dimension"]
    else:
        # Default input shapes for MK variant (8ch + 4ch sEMG, 150 samples)
        ch1, L1 = 8, 150
        ch2, L2 = 4, 150
    x1 = torch.randn(1, ch1, L1)
    x2 = torch.randn(1, ch2, L2)

    # 1. Parameter count
    print("\n[1] Parameter Count")
    results["parameters"] = count_parameters(model)
    print(fmt(results["parameters"]))

    # 2. FLOPs
    print("\n[2] FLOPs (fvcore)")
    results["flops"] = count_flops(model, x1, x2)
    print(fmt(results["flops"]))

    # 3. Latency & Memory across configurations
    results["latency"] = {}

    # 3a. FP32 CPU
    print(f"\n[3a] FP32 CPU  (warmup={N_WARMUP}, runs={N_RUNS})")
    results["latency"]["FP32 CPU"] = measure_latency_and_memory(model, x1, x2, device="cpu")
    print(fmt(results["latency"]["FP32 CPU"]))

    # 3a2. FP16 CPU
    print(f"\n[3a2] FP16 CPU  (warmup={N_WARMUP}, runs={N_RUNS})")
    model_fp16_cpu = model.half().cpu()
    x1_fp16_cpu, x2_fp16_cpu = x1.half(), x2.half()
    results["latency"]["FP16 CPU"] = measure_latency_and_memory(model_fp16_cpu, x1_fp16_cpu, x2_fp16_cpu, device="cpu")
    print(fmt(results["latency"]["FP16 CPU"]))
    # Restore model to FP32
    model = model.float()

    if torch.cuda.is_available():
        torch.cuda.set_device(CUDA_DEVICE)
        print(f"  Using device: {CUDA_DEVICE} ({torch.cuda.get_device_name(CUDA_DEVICE)})")

        # 3b. FP32 CUDA
        print(f"\n[3b] FP32 CUDA  (warmup={N_WARMUP}, runs={N_RUNS})")
        results["latency"]["FP32 CUDA"] = measure_latency_and_memory(model, x1, x2, device=CUDA_DEVICE)
        print(fmt(results["latency"]["FP32 CUDA"]))

        # 3c. FP16 CUDA
        print(f"\n[3c] FP16 CUDA  (warmup={N_WARMUP}, runs={N_RUNS})")
        model_fp16 = model.half().to(CUDA_DEVICE)
        x1_fp16, x2_fp16 = x1.half(), x2.half()
        results["latency"]["FP16 CUDA"] = measure_latency_and_memory(model_fp16, x1_fp16, x2_fp16, device=CUDA_DEVICE)
        print(fmt(results["latency"]["FP16 CUDA"]))

        # 3d. Compiled/Optimized model
        print(f"\n[3d] Compiled Model  (warmup={N_WARMUP}, runs={N_RUNS})")
        model_compiled, compile_name = try_compile_optimized(model, x1, x2, device=CUDA_DEVICE)
        if model_compiled is not None:
            results["latency"][compile_name] = measure_latency_and_memory(
                model_compiled, x1.float(), x2.float(), device=CUDA_DEVICE
            )
            print(fmt(results["latency"][compile_name]))
        else:
            print("  Skipped (compilation failed)")
    else:
        print("\n[3b-3d] Skipped (no CUDA device)")

    # 4. Generate report
    print("\n[4] Generating report...")
    report = generate_report(results, "benchmark_report.md")
    print(report)

    print("\n" + "=" * 60)
