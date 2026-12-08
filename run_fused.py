"""Reproduce the paper's measurements.

Usage:
    python run_fused.py <gray|rgb> <256|512|1024|2048> <Pixel|Convolution> <8|16> <fused|deep> [--image PATH] [--c C]

  fused : fused depth-1 server circuit (fused_server.py), modulus chain [60, 40, 60]
  deep  : original unfused depth-7 server circuit, modulus chain [60, 40*7, 60] (ablation)
  --image PATH : use this image instead of images/si_<size>_<gray|rgb>.png
  --c C        : override the number of retained coefficients (cutoff sweep)

Prints one CSV line:
  variant,mode,size,op,m,N,upload_MiB,download_MiB,client_enc_s,server_s,client_dec_s,SSI_o,SSI_r
SSI_o: against the original; SSI_r: against the same operation applied to the plaintext image.
For colour, SSI is computed on the Y plane.
"""
import argparse, os, sys, time, contextlib, io, importlib.util
import matplotlib; matplotlib.use("Agg")
matplotlib.use = lambda *args, **kw: None   # keep the headless backend when the pipeline modules request TkAgg
import numpy as np, cv2, tenseal as ts
from skimage.metrics import structural_similarity as ssim
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fused_server import build_fused_map, server_fused, KERNEL

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["gray", "rgb"]); ap.add_argument("size", type=int)
ap.add_argument("op", choices=["Pixel", "Convolution"]); ap.add_argument("m", type=int, choices=[8, 16])
ap.add_argument("variant", choices=["fused", "deep"]); ap.add_argument("--image"); ap.add_argument("--c", type=int, default=0)
a = ap.parse_args(); q = 50; ov = a.op == "Convolution"
c = a.c or {("Convolution", 8): 30, ("Pixel", 8): 22, ("Convolution", 16): 70, ("Pixel", 16): 63}[(a.op, a.m)]

def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M); return M
M = load("grayscale" if a.mode == "gray" else "rgb_maxpack_1024")
if a.image:
    M.load_image = lambda s: cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    M.load_color_image = lambda s: cv2.imread(a.image, cv2.IMREAD_COLOR)
Q = M.get_quantization_matrix(a.m, q); T = M.get_dct_matrix(a.m); zz = M.zigzag_indices(a.m)
chain = [60, 40, 60] if a.variant == "fused" else [60, 40, 40, 40, 40, 40, 40, 40, 60]

def mkctx(N):
    cx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=N, coeff_mod_bit_sizes=chain)
    cx.global_scale = 2 ** 40; return cx

def server(cts, ctx, nb):
    if a.variant == "deep":
        d = M.server_homomorphic_decompress(cts, ctx, a.m, c, nb, q)
        if a.mode == "gray":
            p = M.server_process_convolution(d, a.m) if ov else M.server_process_pixelwise(d, a.m)
        else:
            p = M.server_process(d, a.m, a.op)
        return M.server_homomorphic_compress(p, a.m, c, ctx, q)
    A, b = build_fused_map(a.m, c, Q, T, zz, a.op, a.mode)
    return server_fused(cts, ctx, A, b, nb)

size_of = lambda L: sum(len(x.serialize()) for x in L)
sharpen = lambda x: np.clip(cv2.filter2D(x.astype(float), -1, KERNEL, borderType=cv2.BORDER_REFLECT_101), 0, 255).astype(np.uint8)
with contextlib.redirect_stdout(io.StringIO()):
    if a.mode == "gray":
        img = M.load_image(a.size); N = 16384 if a.size in (256, 512) else 32768; ctx = mkctx(N)
        t0 = time.time(); cts, shape, blk = M.client_compress_and_encrypt(img, ctx, a.m, c, q, ov); te = time.time() - t0
        nb = blk[0]; up = size_of(cts)
        t0 = time.time(); r = server(cts, ctx, nb); tsv = time.time() - t0; down = size_of(r)
        t0 = time.time(); out = M.client_decrypt_and_decompress(r, ctx, shape, a.m, c, q, ov); td = time.time() - t0
        orig = img; ref = sharpen(orig) if ov else np.clip(orig * 1.3, 0, 255).astype(np.uint8)
    else:
        bgr = M.load_color_image(a.size)
        yb = M.compute_block_count(a.size, a.size, a.m, ov); cb = M.compute_block_count(a.size // 2, a.size // 2, a.m, ov)
        _, N = M.generate_ckks_context(yb + 2 * cb); ctx = mkctx(N)
        t0 = time.time(); cts, meta = M.client_compress_and_encrypt_rgb(bgr, ctx, m=a.m, c=c, quality=q, use_overlap_trick=ov); te = time.time() - t0
        nb = meta["y_blocks"] + 2 * meta["chroma_blocks"]; up = size_of(cts)
        t0 = time.time(); r = server(cts, ctx, nb); tsv = time.time() - t0; down = size_of(r)
        t0 = time.time()
        out, _, _ = M.client_decrypt_packed_triple(r, meta["y_shape"], meta["chroma_shape"], meta["y_blocks"], meta["chroma_blocks"], a.m, c, q, ov)
        td = time.time() - t0
        orig, _, _ = M.split_and_subsample_chroma(bgr)
        ref = sharpen(orig) if ov else (255 - orig.astype(int)).astype(np.uint8)
print(f"{a.variant},{a.mode},{a.size},{a.op},{a.m},{N},{up/2**20:.2f},{down/2**20:.2f},{te:.2f},{tsv:.2f},{td:.2f},"
      f"{ssim(orig, out, data_range=255):.3f},{ssim(ref, out, data_range=255):.3f}", flush=True)
