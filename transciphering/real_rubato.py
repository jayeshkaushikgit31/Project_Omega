#!/usr/bin/env python3
"""
Image front-end of the Rubato -> CKKS (RtF) transciphering system.

Architecture (all of it real, nothing simulated):

    real_rubato.py  --files-->  rubato_client (Go)  --HTTP-->  rubato_server (Go)
    (images, tiling,            (secret key, Rubato key,       (public keys only:
     packing, verification)      real Rubato encryption,        FV transciphering, HalfBoot,
                                 key upload, decryption)        homomorphic 3x3 filter)

* This script normalises pixels to m = x/127.5 - 1 (RtF needs messages in [-1, 1]), cuts every colour channel into
  (TILE+2)x(TILE+2) tiles with a 1-pixel halo and PACKS many tiles per ciphertext: one batch is 12 Rubato words x N
  slots, a tile occupies a contiguous raster block inside one half of one word, so inside the server a slot
  rotation by +-1 / +-row_width really is a horizontal / vertical pixel neighbour.
* The Go client holds ALL secrets (CKKS/FV secret key, Rubato key), encrypts with a real Rubato128S including its
  Gaussian noise, sends only symmetric ciphertexts, and decrypts the returned CKKS ciphertexts itself.
* The Go server holds only public material and can decrypt nothing.
* The first run uploads the evaluation keys (tens of GB, streamed); later runs reuse the server session.

Start the server first, for example:   ./rubato_server --addr 127.0.0.1:8443 --token SECRET --workers 12
Then:                                  RUBATO_TOKEN=SECRET python real_rubato.py --size 256 --op convolution --save out.png
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_EXE = ".exe" if os.name == "nt" else ""
GO_CLIENT_PATH = os.environ.get("RUBATO_CLIENT", os.path.join(BASE_DIR, "go_real_rubato", "rubato_client" + _EXE))
DEFAULT_TILE = 32


def get_config(client_bin):
    res = subprocess.run([client_bin, "--config"], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"`rubato_client --config` failed:\n{res.stderr}")
    for line in reversed(res.stdout.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError("`rubato_client --config` printed no JSON")


# ----------------------------------------------------------------------------
# Tiling and packing
# ----------------------------------------------------------------------------
def build_units(m_img, tile):
    """(H,W,3) normalised image -> (n_units, (tile+2)^2) halo tiles, ordered (channel, tile_row, tile_col)."""
    H, W, _ = m_img.shape
    Hp, Wp = -(-H // tile) * tile, -(-W // tile) * tile
    p = np.pad(m_img, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="edge")
    p = np.pad(p, ((1, 1), (1, 1), (0, 0)), mode="edge")  # halo
    ext = tile + 2
    planes = []
    for ch in range(3):
        win = np.lib.stride_tricks.sliding_window_view(p[:, :, ch], (ext, ext))[::tile, ::tile]
        planes.append(win.reshape(-1, ext * ext))
    return np.concatenate(planes, axis=0), (Hp, Wp)


def pack_units(units, n, area, n_words):
    """units -> (n_batches, n_words, N): data index = half*S + unit*area + raster offset."""
    s = n // 2
    per_half = s // area
    per_batch = n_words * 2 * per_half
    n_units = units.shape[0]
    n_batches = -(-n_units // per_batch)
    padded = np.zeros((n_batches * per_batch, area))
    padded[:n_units] = units
    grid = np.zeros((n_batches, n_words, 2, s))
    grid[:, :, :, : per_half * area] = padded.reshape(n_batches, n_words, 2, per_half * area)
    return grid.reshape(n_batches, n_words, n), per_half


def unpack_units(grid, n_units, n, area, per_half, n_words):
    s = n // 2
    g = grid.reshape(grid.shape[0], n_words, 2, s)[:, :, :, : per_half * area]
    return g.reshape(-1, area)[:n_units]


def assemble_image(units_out, shape_p, tile):
    Hp, Wp = shape_p
    ext = tile + 2
    inner = units_out.reshape(3, Hp // tile, Wp // tile, ext, ext)[:, :, :, 1 : tile + 1, 1 : tile + 1]
    return inner.transpose(1, 3, 2, 4, 0).reshape(Hp, Wp, 3)


def reference_result(img_u8, op):
    """Plain numpy result with the same edge padding: kernel [0 -1 0; -1 5 -1; 0 -1 0] or inversion."""
    x = img_u8.astype(np.float64)
    if op == "pixel":
        return 255.0 - x
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return 5.0 * x - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]


def mb(x):
    return x / 1024**2


def gb(x):
    return x / 1024**3


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Rubato -> CKKS transciphering client front-end")
    ap.add_argument("--size", type=int, help="image size: 256, 512, 1024 or 2048")
    ap.add_argument("--op", choices=["pixel", "convolution"], help="operation")
    ap.add_argument("--tile", type=int, default=DEFAULT_TILE, help="tile size (output pixels per side)")
    ap.add_argument("--server", default=os.environ.get("RUBATO_SERVER", "http://127.0.0.1:8443"))
    ap.add_argument("--token", default=os.environ.get("RUBATO_TOKEN", ""), help="bearer token (or env RUBATO_TOKEN)")
    ap.add_argument("--ca-file", default="", help="PEM certificate to trust for an https server")
    ap.add_argument("--state-dir", default=os.path.join(BASE_DIR, "rubato_state"),
                    help="where the Go client keeps the secret key, the Rubato key and the session id (SECRET)")
    ap.add_argument("--client-bin", default=GO_CLIENT_PATH)
    ap.add_argument("--new-session", action="store_true", help="discard the stored session, upload fresh keys")
    ap.add_argument("--drop-session", action="store_true", help="free the server session afterwards")
    ap.add_argument("--keygen-workers", type=int, default=4)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--save", default="", help="save the processed image to this PNG file (useful on a headless server)")
    args = ap.parse_args()

    if not os.path.exists(args.client_bin):
        print(f"ERROR: Go client not found at {args.client_bin} (build it: go build -o rubato_client ./client)")
        return 1

    cfg = get_config(args.client_bin)
    img_size = args.size or int(input("Enter image size (256, 512, 1024, 2048): ").strip())
    op = args.op or input("Enter operation (Pixel or Convolution): ").strip().lower()
    if op not in ("pixel", "convolution"):
        print(f"ERROR: unknown operation {op!r}")
        return 1

    tile = args.tile
    ext = tile + 2
    area = ext * ext
    n = 1 << int(cfg["log_n"])
    s = n // 2
    n_words = int(cfg["output_size"])
    t = int(cfg["plain_modulus"])
    if area > s:
        print(f"ERROR: a {ext}x{ext} tile ({area} slots) does not fit in N/2 = {s} slots")
        return 1

    original_img = Image.open(f"images/si_{img_size}_rgb.png").convert("RGB")
    img_u8 = np.array(original_img, dtype=np.uint8)
    H, W, _ = img_u8.shape

    m_img = img_u8.astype(np.float64) / 127.5 - 1.0  # [-1, 1]
    units, shape_p = build_units(m_img, tile)
    n_units = units.shape[0]
    grid, per_half = pack_units(units, n, area, n_words)
    n_batches = grid.shape[0]
    assert np.array_equal(unpack_units(grid, n_units, n, area, per_half, n_words), units), "packing is inconsistent"
    print(
        f"{img_size}x{img_size} RGB -> {n_units} single-channel tiles of {tile}x{tile} (+halo), {per_half} per "
        f"half-ciphertext, {n_batches} batch(es) of {n_words} ciphertexts"
    )

    with tempfile.TemporaryDirectory() as tmp:
        in_path, out_path, stats_path = (os.path.join(tmp, f) for f in ("msgs.f64", "out.f32", "stats.json"))
        grid.astype("<f8").tofile(in_path)

        cmd = [
            args.client_bin, "--server", args.server, "--state-dir", args.state_dir,
            "--in", in_path, "--out", out_path, "--stats", stats_path,
            "--op", op, "--row-width", str(ext), "--keygen-workers", str(args.keygen_workers),
        ]
        if args.ca_file:
            cmd += ["--ca-file", args.ca_file]
        if args.new_session:
            cmd.append("--new-session")
        if args.drop_session:
            cmd.append("--drop-session")
        env = dict(os.environ)
        if args.token:
            env["RUBATO_TOKEN"] = args.token  # via the environment, not argv

        t0 = time.time()
        rc = subprocess.run(cmd, env=env).returncode  # the client logs progress on stderr
        total = time.time() - t0
        if rc != 0:
            print(f"\nrubato_client failed (exit code {rc}); see its log above.")
            return 1

        with open(stats_path) as f:
            st = json.load(f)
        res = np.fromfile(out_path, dtype="<f4").astype(np.float64)
        if res.size != n_batches * n_words * n:
            print(f"ERROR: result has {res.size} values, expected {n_batches * n_words * n}")
            return 1
        out_grid = res.reshape(n_batches, n_words, n)

    # --- reassemble and verify against the plain computation ---
    units_out = unpack_units(out_grid, n_units, n, area, per_half, n_words)
    out_m = assemble_image(units_out, shape_p, tile)[:H, :W, :]
    out_f = (out_m + 1.0) * 127.5  # back to pixel units
    out = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)

    ref_f = reference_result(img_u8, op)
    ref = np.clip(np.rint(ref_f), 0, 255).astype(np.uint8)
    err = np.abs(out_f - ref_f)
    mism = int(np.count_nonzero(out != ref))

    bits = math.ceil(math.log2(t))
    ideal_sym = n_batches * n_words * n * bits / 8
    print("\n========================= REPORT =========================")
    print(f"Image:                       {img_size}x{img_size} RGB, operation: {op}")
    print(f"Packing:                     {n_units} tiles -> {n_batches} batch(es) x {n_words} ciphertexts")
    if st["session_reused"]:
        print("Session:                     reused (evaluation keys were already on the server)")
    else:
        print(f"Session setup (one-time):    {st['setup_seconds']:.1f} s, of which server finalize {st['finalize_seconds']:.1f} s")
        print(f"  public key:                {mb(st['public_key_bytes']):.1f} MB")
        print(f"  relinearisation key:       {mb(st['relin_key_bytes']):.1f} MB")
        print(f"  rotation keys:             {st['rotation_key_count']} keys, {gb(st['rotation_key_bytes']):.2f} GB")
        print(f"  FV-encrypted Rubato key:   {mb(st['rubato_key_bytes']):.1f} MB")
        print(f"  total uploaded:            {gb(st['setup_upload_bytes']):.2f} GB (measured on the wire)")
    print(f"Per image, client -> server: {mb(st['compute_upload_bytes']):.2f} MB measured "
          f"(symmetric ciphertext: {mb(ideal_sym):.2f} MB at {bits} bit/value; raw image {mb(H * W * 3):.2f} MB)")
    print(f"Per image, server -> client: {mb(st['compute_download_bytes']):.2f} MB measured (CKKS ciphertexts)")
    print(f"Client Rubato encryption:    {st['encrypt_seconds']:.2f} s")
    print(f"Server compute:              {st['server_seconds']:.2f} s (transciphering + HalfBoot + {op})")
    print(f"Client decryption:           {st['decrypt_seconds']:.2f} s")
    print(f"Total wall time:             {total:.2f} s (includes session setup if it was not reused)")
    print(f"Max |error| vs plain ref:    {err.max():.4f} pixel levels (mean {err.mean():.5f})")
    print(f"Pixels differing from ref:   {mism} of {out.size} after rounding to uint8")
    print("==========================================================\n")

    if args.save:
        Image.fromarray(out).save(args.save)
        print(f"Processed image saved to {args.save}")

    has_display = sys.platform in ("win32", "darwin") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if not args.no_plot and not has_display:
        print("(no display available: skipping the plot; use --save out.png to keep the processed image)")
    if not args.no_plot and has_display:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(original_img)
        axes[0].set_title("Original")
        axes[0].axis("off")
        axes[1].imshow(out)
        axes[1].set_title(f"Processed ({op})")
        axes[1].axis("off")
        plt.tight_layout()
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())