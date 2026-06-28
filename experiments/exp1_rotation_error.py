import numpy as np
import matplotlib.pyplot as plt


def quantize_dequantize(x, bits):
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1

    scale = np.max(np.abs(x)) / qmax
    if scale == 0:
        return x.copy()

    q = np.round(x / scale)
    q = np.clip(q, qmin, qmax)

    return q * scale


def apply_rope(x, position, base=10000.0):
    """
    x: shape (d,)
    """
    d = x.shape[0]
    assert d % 2 == 0

    half = d // 2
    freq = 1.0 / (base ** (np.arange(0, half) / half))
    theta = position * freq

    x1 = x[0::2]
    x2 = x[1::2]

    cos = np.cos(theta)
    sin = np.sin(theta)

    y = np.empty_like(x)
    y[0::2] = x1 * cos - x2 * sin
    y[1::2] = x1 * sin + x2 * cos

    return y


def mse(a, b):
    return np.mean((a - b) ** 2)


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def main():
    np.random.seed(0)

    d = 128
    position = 1024
    bits_list = [8, 6, 4, 3, 2]

    x = np.random.randn(d).astype(np.float32)

    rope_fp32 = apply_rope(x, position)

    results = []

    for bits in bits_list:
        # Case A: Quantize -> Dequantize -> RoPE
        x_qdq = quantize_dequantize(x, bits)
        rope_after_qdq = apply_rope(x_qdq, position)

        # Case B: RoPE -> Quantize -> Dequantize
        rope_qdq = quantize_dequantize(rope_fp32, bits)

        results.append({
            "bits": bits,
            "mse_quant_before_rope": mse(rope_fp32, rope_after_qdq),
            "mse_quant_after_rope": mse(rope_fp32, rope_qdq),
            "cos_quant_before_rope": cosine_similarity(rope_fp32, rope_after_qdq),
            "cos_quant_after_rope": cosine_similarity(rope_fp32, rope_qdq),
        })

    print("bits | MSE(before RoPE) | MSE(after RoPE) | Cos(before) | Cos(after)")
    for r in results:
        print(
            f"{r['bits']:>4} | "
            f"{r['mse_quant_before_rope']:.8f} | "
            f"{r['mse_quant_after_rope']:.8f} | "
            f"{r['cos_quant_before_rope']:.8f} | "
            f"{r['cos_quant_after_rope']:.8f}"
        )

    bits = [r["bits"] for r in results]
    mse_before = [r["mse_quant_before_rope"] for r in results]
    mse_after = [r["mse_quant_after_rope"] for r in results]

    plt.figure()
    plt.plot(bits, mse_before, marker="o", label="Quantize before RoPE")
    plt.plot(bits, mse_after, marker="o", label="Quantize after RoPE")
    plt.xlabel("Quantization bits")
    plt.ylabel("MSE")
    plt.title("Quantization Error Before/After RoPE")
    plt.gca().invert_xaxis()
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()
