"""GenNet-4M. One graph, OIHW weights, portable float32 checkpoints."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "champion_s2b_it1500_ema.npz"
DEFAULT_WEIGHTS_SHA256 = "797598aa2e1b66d89efa536a318eaa640d75d12e27d01f9aabfe283feec0081c"

_COORDS = np.indices((12, 12)).reshape(2, -1).T
_ANGLE = np.pad((_COORDS[:, :, None] * 10000.0 ** (-np.arange(8) / 8)).reshape(144, 16), ((6, 0), (0, 0)))
_ROPE_CO = np.cos(_ANGLE).astype(np.float32)
_ROPE_SI = np.sin(_ANGLE).astype(np.float32)


def load(weights_path=None):
    """Load float32 GenNet-4M EMA weights without unpickling."""
    target = Path(weights_path).expanduser().resolve() if weights_path else DEFAULT_WEIGHTS
    if not target.is_file():
        raise FileNotFoundError(f"Weight file not found: {target}")
    raw = target.read_bytes()
    if weights_path is None:
        digest = sha256(raw).hexdigest()
        if digest != DEFAULT_WEIGHTS_SHA256:
            raise ValueError(f"Unexpected default GenNet weights SHA-256: {digest}")
    with np.load(BytesIO(raw), allow_pickle=False) as weights:
        data = dict(weights)
    if len(data) != 94:
        raise ValueError(f"Expected 94 tensors in GenNet-4M checkpoint, got {len(data)}")
    return data


def fast_rms(a, w):
    import jax
    import jax.numpy as m
    inv = jax.lax.rsqrt(m.mean(a.astype(m.float32) ** 2, axis=-1, keepdims=True) + 1e-6)
    return (a * inv.astype(a.dtype)) * w


def forward(p, x, s, g, mask):
    import jax.numpy as m
    import jax
    cat = m.concatenate
    tr = lambda a, *dims: m.transpose(a, dims)
    const = lambda a: m.asarray(a, dtype=x.dtype)
    silu = lambda z: z * jax.lax.logistic(z)
    fp = lambda a: a.astype(m.float32)
    B = x.shape[0]
    attn_impl = "cudnn" if x.dtype in (m.bfloat16, m.float16) else None

    def linear(a, k):
        return a @ p[k].T + p.get(k + ".b", 0)

    def rms(a, k):
        w = (
            p[k].reshape(1, 1, 8, 32)
            if (a.ndim == 4 and a.shape[-1] == 32)
            else p[k].reshape((1,) * (a.ndim - 1) + (a.shape[-1],))
        )
        return fast_rms(a, w)

    def mlp(a, k):
        b = linear(a, k + "in")
        h = b.shape[-1] // 2
        return linear(silu(b[..., :h]) * b[..., h:], k + "out")

    def conv2d(a, k, stride=1, pad=0, groups=1, in_fmt="NHWC"):
        b = jax.lax.conv_general_dilated(
            a,
            p[k],
            (stride, stride),
            ((pad, pad), (pad, pad)),
            feature_group_count=groups,
            dimension_numbers=(in_fmt, "OIHW", "NHWC"),
        )
        return b + p[k + ".b"].reshape(1, 1, 1, -1)

    def conv1d(a, k, stride=1, pad=0, in_fmt="NWC"):
        b = jax.lax.conv_general_dilated(
            a,
            p[k],
            (stride,),
            ((pad, pad),),
            dimension_numbers=(in_fmt, "OIW", "NWC"),
        )
        return b + p[k + ".b"].reshape(1, 1, -1)

    def block(a, k):
        return a + mlp(rms(conv2d(a, k, pad=1, groups=96), k + "n"), k)

    skip = rms(conv2d(x, "stem", pad=1, in_fmt="NCHW"), "stemn")
    skip = block(block(skip, "l0"), "l1")
    spatial = rms(conv2d(skip, "down", 2), "downn").reshape(B, 144, 256)
    for i, (stride, pad) in enumerate([(2, 2), (4, 2), (4, 2), (4, 0)]):
        s = silu(rms(conv1d(s, "s" + str(i), stride, pad, in_fmt="NCW" if i == 0 else "NWC"), "sn" + str(i)))
    scores = linear(s, "score") + p["pos"]
    gl = linear(g, "global")[:, None, :]
    a = cat((cat((gl * 0 + p["val"], gl, scores), 1) + p["type"], spatial), 1)
    co, si = const(_ROPE_CO)[None, :, None, :], const(_ROPE_SI)[None, :, None, :]

    def rope(b):
        b2 = b.reshape(B, 150, 8, 16, 2)
        u, v = b2[..., 0], b2[..., 1]
        return m.stack((u * co - v * si, u * si + v * co), -1).reshape(B, 150, 8, 32)

    for i in range(5):
        k = "t" + str(i)
        qkv = linear(rms(a, k + "a"), k + "qkv").reshape(B, 150, 3, 8, 32)
        q, h, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q, h = rope(rms(q, k + "q")), rope(rms(h, k + "k"))
        z = jax.nn.dot_product_attention(q, h, v, implementation=attn_impl)
        a = a + linear(z.reshape(B, 150, 256), k + "o")
        a = a + mlp(rms(a, k + "b"), k)
    a = rms(a, "final")
    v = linear(silu(linear(a[:, 0], "vh")), "value")
    wait = linear(a[:, :2].reshape(B, 512), "pass")
    up = linear(a[:, 6:], "up").reshape(B, 12, 12, 96, 2, 2)
    up = tr(up, 0, 1, 4, 2, 5, 3).reshape(B, 24, 24, 96)
    z = block(linear(cat((skip, up), -1), "merge"), "l2")
    moves = tr(linear(rms(z, "last"), "move"), 0, 3, 1, 2).reshape(B, -1)
    logits = fp(cat((moves, wait), 1))
    return m.where(mask, logits, -1e9), fp(v)
