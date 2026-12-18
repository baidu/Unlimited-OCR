# Running Unlimited-OCR-2 on AMD GPUs (ROCm) — Strix Halo / gfx1151 example

Unlimited-OCR-2 is tested on NVIDIA CUDA hardware, but the Transformers
inference path also runs on AMD GPUs. This document records a verified,
end-to-end setup on an AMD Radeon 8060S iGPU (Strix Halo, `gfx1151`) and
should transfer to other ROCm-supported cards.

Tested environment (December 2026):

| Component | Version |
|---|---|
| OS / kernel | Linux 7.0.0-44 (AMD vendor ROCm 10.1 driver stack) |
| Python | 3.12 |
| PyTorch | `2.15.0+rocm10.1.0` (TheRock build, see below) |
| transformers | 4.52.1 |

## Why the stock CUDA instructions do not work as-is on AMD

Two issues, both external to the model weights:

1. **No gfx1151 kernels in official PyTorch ROCm wheels.** The official
   `download.pytorch.org` ROCm wheels target datacenter / discrete-Radeon
   archs. On gfx1151 they either segfault at first HIP call (version skew
   against a newer vendor driver) or fail with "no kernel image for device".
   PyTorch's own ROCm-10.1 wheels need `HSA_OVERRIDE_GFX_VERSION=11.0.0`
   (running gfx110X code objects on gfx1151), which is unsupported.

   The clean fix is AMD's own [TheRock](https://github.com/ROCm/TheRock)
   builds, which ship per-arch extras and bundle a matching ROCm userspace:

   ```shell
   uv venv --python 3.12
   source .venv/bin/activate
   uv pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
       "torch[device-gfx1151]" "torchvision[device-gfx1151]"
   # everything else from PyPI; torch is already satisfied
   uv pip install transformers==4.52.1 accelerate pillow
   ```

   Replace the `device-gfx1151` extra with your GPU's arch. Available
   extras are listed in TheRock's `SUPPORTED_GPUS.md`. (Verified with
   `torch==2.15.0+rocm10.1.0`; the unpinned extra currently resolves to a
   newer `rocm10.2.0` build.)

2. **The vendored Triton attention kernel does not compile on Triton 3.9**
   (shipped with torch >= 2.15): it uses `tl.make_block_ptr`, which was
   removed in favor of the tensor-descriptor API. The model already has a
   PyTorch fallback attention path; force it with:

   ```python
   from transformers import AutoConfig
   cfg = AutoConfig.from_pretrained("baidu/Unlimited-OCR-2", trust_remote_code=True)
   cfg.dash_use_triton = False   # use the non-Triton fallback attention
   model = AutoModel.from_pretrained("baidu/Unlimited-OCR-2", config=cfg,
                                     trust_remote_code=True, use_safetensors=True,
                                     torch_dtype=torch.bfloat16).eval().cuda()
   ```

   This keeps the fix out of the model code. (The fallback is measurably
   slower than the Triton kernel would be, but is fully functional.)

## Verified result

Single-page OCR of a test image on the Radeon 8060S: correct structured
output (`<PAGE><BLOCK>...<FORK>` blocks) in ~11 s. Multi-page
`infer_multi` verified with distinct pages in document order.

## Example script

[`scripts/infer_rocm.py`](../scripts/infer_rocm.py) wraps single- and
multi-page inference with the config override above, in the same style as
the README's Transformers examples.

## Notes

- The SGLang serving path is CUDA-specific and was not attempted on AMD.
- Keep any ROCm-related env vars (`HSA_OVERRIDE_GFX_VERSION`,
  `TORCH_BLAS_PREFER_HIPBLASLT`, ...) **unset** when using TheRock wheels —
  they are workarounds for the mismatched-wheel situation and only hurt here.
