"""Install a minimal mamba_ssm shim providing only rmsnorm_fn.

The BF16 Nemotron model requires `from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn`.
Installing the full mamba-ssm package requires compiling CUDA extensions which times out
in Modal's image builder. This script creates a minimal shim with a pure-PyTorch
implementation of rmsnorm_fn (from mamba-ssm's own reference implementation).
"""
import os
import sys

# Find site-packages directory
site_packages = None
for p in sys.path:
    if p.endswith("site-packages") and os.path.isdir(p):
        site_packages = p
        break
if site_packages is None:
    site_packages = "/usr/local/lib/python3.12/site-packages"

pkg = os.path.join(site_packages, "mamba_ssm")
ops = os.path.join(pkg, "ops")
triton_dir = os.path.join(ops, "triton")

os.makedirs(triton_dir, exist_ok=True)

# __init__.py for mamba_ssm
with open(os.path.join(pkg, "__init__.py"), "w") as f:
    f.write('__version__ = "2.3.0"\n')

# __init__.py for mamba_ssm.ops
with open(os.path.join(ops, "__init__.py"), "w") as f:
    f.write("")

# __init__.py for mamba_ssm.ops.triton
with open(os.path.join(triton_dir, "__init__.py"), "w") as f:
    f.write("")

# layernorm_gated.py with rmsnorm_fn — pure PyTorch reference implementation
layernorm_code = '''
import torch
import torch.nn.functional as F


def rmsnorm_fn(x, weight, bias=None, z=None, eps=1e-6, group_size=None,
               norm_before_gate=True, upcast=True):
    """RMS normalization with optional gating (pure PyTorch, no CUDA extensions).

    This is the reference implementation from mamba-ssm's layernorm_gated.py.
    """
    dtype = x.dtype
    N = x.shape[-1]
    weight = weight.float()
    bias = bias.float() if bias is not None else None
    if upcast:
        x = x.float()
        z = z.float() if z is not None else z
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
    if group_size is None:
        rstd = 1 / torch.sqrt((x.square()).mean(dim=-1, keepdim=True) + eps)
        out = (x * rstd * weight) + bias if bias is not None else (x * rstd * weight)
    else:
        # Group RMS norm
        x_shape = x.shape
        x_group = x.view(*x_shape[:-1], -1, group_size)
        rstd = 1 / torch.sqrt((x_group.square()).mean(dim=-1, keepdim=True) + eps)
        out = x_group * rstd
        out = out.view(*x_shape) * weight
        if bias is not None:
            out = out + bias
    if z is not None and norm_before_gate:
        out *= F.silu(z)
    return out.to(dtype)
'''

with open(os.path.join(triton_dir, "layernorm_gated.py"), "w") as f:
    f.write(layernorm_code)

# Also create stubs for selective_state_update and ssd_combined
# These are optional (guarded by is_mamba_2_ssm_available()) but having the module
# exist prevents import errors
selective_state_update_code = '''
def selective_state_update(*args, **kwargs):
    raise NotImplementedError("selective_state_update stub - full mamba-ssm not installed")
'''

with open(os.path.join(triton_dir, "selective_state_update.py"), "w") as f:
    f.write(selective_state_update_code)

ssd_combined_code = '''
def mamba_chunk_scan_combined(*args, **kwargs):
    raise NotImplementedError("mamba_chunk_scan_combined stub - full mamba-ssm not installed")

def mamba_split_conv1d_scan_combined(*args, **kwargs):
    raise NotImplementedError("mamba_split_conv1d_scan_combined stub - full mamba-ssm not installed")
'''

with open(os.path.join(triton_dir, "ssd_combined.py"), "w") as f:
    f.write(ssd_combined_code)

print(f"mamba_ssm shim installed to {pkg}")
print(f"  - rmsnorm_fn (pure PyTorch)")
print(f"  - selective_state_update (stub)")
print(f"  - ssd_combined (stub)")
