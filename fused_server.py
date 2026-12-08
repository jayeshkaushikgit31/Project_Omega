"""Fused depth-1 server circuit for the compression-first CKKS image pipeline.

The server's decompress -> process -> recompress steps (dequantise by Q, inverse DCT,
+128, operation, -128, DCT, scale by 1/Q, keep the first c zigzag coefficients) are all
affine and identical for every block (= every slot). Their composition is one affine map
    y = A x + b,   A in R^{c x c}, b in R^c,
which the server precomputes in the clear from public parameters and then evaluates with
at most c^2 plaintext-ciphertext multiplications and ONE multiplicative level.
This lets the CKKS context use the 3-prime chain [60, 40, 60] instead of 9 primes.
"""
import numpy as np
import tenseal as ts

FUSED_CHAIN = [60, 40, 60]
KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64)


def plain_server_block(x, m, c, Q, T, zz, operation, mode):
    """Plaintext replica of the unfused server circuit for ONE block's c coefficients."""
    G = np.zeros((m, m))
    for k in range(c):
        r, cc = zz[k]
        G[r, cc] = x[k] * Q[r, cc]
    P = T.T @ G @ T + 128.0
    if operation == 'Convolution':          # overlap trick: border pixels pass through
        R = P.copy()
        for i in range(1, m - 1):
            for j in range(1, m - 1):
                R[i, j] = (P[i - 1:i + 2, j - 1:j + 2] * KERNEL).sum()
        P = R
    elif mode == 'gray':                    # brightening
        P = P * 1.3
    else:                                   # colour: inversion
        P = -P + 255.0
    F = T @ (P - 128.0) @ T.T
    return np.array([F[zz[k][0], zz[k][1]] / Q[zz[k][0], zz[k][1]] for k in range(c)])


def build_fused_map(m, c, Q, T, zz, operation, mode):
    b = plain_server_block(np.zeros(c), m, c, Q, T, zz, operation, mode)
    A = np.stack([plain_server_block(np.eye(c)[i], m, c, Q, T, zz, operation, mode) - b
                  for i in range(c)], axis=1)
    A[np.abs(A) < 1e-12] = 0.0
    return A, b


def server_fused(cts, context, A, b, num_blocks):
    """Evaluate y_j = sum_i A[j,i] * ct_i + b_j homomorphically (depth 1, no rotations)."""
    out = []
    for j in range(A.shape[0]):
        acc = None
        for i in np.nonzero(A[j])[0]:
            t = cts[i] * float(A[j, i])
            acc = t if acc is None else acc + t
        out.append(acc + float(b[j]) if acc is not None
                   else ts.ckks_vector(context, [float(b[j])] * num_blocks))
    return out


def make_fused_context(poly_modulus_degree):
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=poly_modulus_degree,
                     coeff_mod_bit_sizes=FUSED_CHAIN)
    ctx.global_scale = 2 ** 40
    return ctx
