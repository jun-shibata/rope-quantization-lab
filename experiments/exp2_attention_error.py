import numpy as np
import matplotlib.pyplot as plt

def quantize_symmetric(x, bits):
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1

    scale = np.max(np.abs(x)) / qmax
    if scale == 0:
        return x.copy()

    q = np.round(x / scale)
    q = np.clip(q, qmin, qmax)

    return q * scale


def apply_rope(x):
    """
    x: [seq_len, dim]
    """
    seq_len, dim = x.shape
    assert dim % 2 == 0

    half = dim // 2
    positions = np.arange(seq_len)[:, None]
    freqs = 1.0 / (10000 ** (np.arange(0, half) / half))

    angles = positions * freqs[None, :]
    cos = np.cos(angles)
    sin = np.sin(angles)

    x1 = x[:, 0::2]
    x2 = x[:, 1::2]

    y = np.empty_like(x)
    y[:, 0::2] = x1 * cos - x2 * sin
    y[:, 1::2] = x1 * sin + x2 * cos

    return y


def mse(a, b):
    return np.mean((a - b) ** 2)


def attention_score(q, k):
    """
    Attention score = QK^T / sqrt(d)
    """
    d = q.shape[-1]
    return q @ k.T / np.sqrt(d)


def main():
    np.random.seed(0)

    seq_len = 128
    dim = 64

    Q = np.random.randn(seq_len, dim).astype(np.float32)
    K = np.random.randn(seq_len, dim).astype(np.float32)

    # Reference
    Q_rope = apply_rope(Q)
    K_rope = apply_rope(K)
    ref_score = attention_score(Q_rope, K_rope)

    results = []
    for bits in [8, 6, 4, 3, 2]:
        # Case A: Quantize -> RoPE
        Q_q_before = quantize_symmetric(Q, bits)
        K_q_before = quantize_symmetric(K, bits)

        Q_q_before_rope = apply_rope(Q_q_before)
        K_q_before_rope = apply_rope(K_q_before)

        score_a = attention_score(Q_q_before_rope, K_q_before_rope)

        # Case B: RoPE -> Quantize
        Q_rope_q = quantize_symmetric(Q_rope, bits)
        K_rope_q = quantize_symmetric(K_rope, bits)

        score_b = attention_score(Q_rope_q, K_rope_q)

        results.append({
            "bits": bits,
            "quantize_before_rope": mse(ref_score, score_a),
            "quantize_after_rope": mse(ref_score, score_b),
        })
        print(f"{bits}-bit")
        print(f"  Case A: quantize before RoPE MSE = {mse(ref_score, score_a):.8f}")
        print(f"  Case B: quantize after  RoPE MSE = {mse(ref_score, score_b):.8f}")
        print()

    bits = [r["bits"] for r in results]
    mse_before = [r["quantize_before_rope"] for r in results]
    mse_after = [r["quantize_after_rope"] for r in results]

    plt.figure()
    plt.plot(bits, mse_before, marker="o", label="Quantize before RoPE")
    plt.plot(bits, mse_after, marker="o", label="Quantize after RoPE")
    plt.xlabel("Quantization bits")
    plt.ylabel("MSE")
    plt.title("Quantization Error of Attention Score Before/After RoPE")
    plt.gca().invert_xaxis()
    plt.grid(True)
    plt.legend()
    plt.show()
if __name__ == "__main__":
    main()
