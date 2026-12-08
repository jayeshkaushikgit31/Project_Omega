# FHE Convolution-Friendly Image Compression Pipeline

This repo contains a grayscale baseline plus a progression of RGB extensions that
reduce homomorphic bandwidth well below the naive "encrypt each channel separately"
approach, culminating in a version that supports 1024×1024×3 images. Also the sample images that we used are provided for reference.

## Idea in one paragraph

Images are split into `m×m` blocks (m = 8 or 16), leveled, DCT'd, quantized against a
JPEG-style quantization matrix, zigzag-scanned, and truncated to a **constant** number
of coefficients `c` per block (constant-time and content-independent, so the cutoff
itself never leaks structural information about the image). Each retained frequency
index is packed across every block into a single CKKS ciphertext via SIMD slots, so
total bandwidth is driven by `c` (the number of ciphertexts), not by image size.

## What's in this repo

| File | Description |
|---|---|
| `grayscale.py` | Grayscale baseline pipeline — compress, encrypt, homomorphic decompress → process (pixel-wise or 3×3 convolution) → recompress, decrypt, reconstruct. |
| `rgb_two_cipher.py` | RGB extension: converts to YCrCb, subsamples chroma 4:2:0, and packs Y, Cr, and Cb into **two** different ciphertext set using pixel brightening as the pointwise operation. Useful for operations that should be applied separately to Luminance and Chrominance.  |
| `rgb_maxpack_1024.py` | RGB extension: converts to YCrCb, subsamples chroma 4:2:0, and packs Y, Cr, and Cb into a **single** ciphertext set using pixel inversion as the pointwise opeartion (the same affine transform for luma and chroma, so no per-channel masking is needed). Adds dynamic CKKS context sizing so 1024×1024 images are supported alongside 256/512. 
| `fused_server.py` | **Fused depth-1 server circuit** used for all results in the paper: the decompress → process → recompress steps are folded into one affine map y = Ax + b on the c retained coefficients (precomputed in the clear), evaluated with one multiplicative level on the 3-prime chain [60, 40, 60]. |
| `run_fused.py` | Non-interactive runner that reproduces every number in the paper (fused circuit, or the original unfused depth-7 circuit for the ablation). |
| `prep_imageset.py` | Writes the 12-image scikit-image test set (512×512) used for the test-set and cutoff results. |
| `results/` | Raw measurements behind the paper's tables (see below). |
| `images/` | Place your own test images here (see Usage below). Our used test images are shared in this folder. |

## Requirements

```bash
pip install tenseal numpy opencv-python scipy matplotlib scikit-image
```

Tested with Python 3.10+. `tenseal` provides the CKKS homomorphic encryption backend;
everything else is standard scientific Python.

## Usage

1. Create an `images/` folder next to the script you're running.
2. Add a **PNG** test image (JPEG sources introduce their own DCT compression and
   4:2:0 chroma subsampling, which compounds with this pipeline's own steps — see the
   in-code notes for details):
   - Grayscale pipeline: `images/si_{size}_gray.png` (e.g. `si_256_gray.png`)
   - RGB pipeline: `images/si_{size}_rgb.png` (e.g. `si_512_rgb.png`)
3. Run the script and answer the interactive prompts:

```bash
python rgb_maxpack_1024.py
```

You'll be asked for:
- **Image size** — 256, 512, or 1024
- **Operation** — `Pixel` (pointwise inversion) or `Convolution` (3×3 sharpen)
- **Block size `m`** — 8 or 16
- **Quality `q`** — 1–99, controls quantization aggressiveness (50 = identity scaling)

The script prints per-stage timing, SSI (structural similarity) against the original,
compression ratio, and bandwidth in both directions, then displays the original vs.
reconstructed image side by side.

## Reproducing the paper

```bash
python run_fused.py gray 1024 Pixel 8 fused          # one row of the grayscale table
python run_fused.py rgb 512 Convolution 8 fused      # one row of the colour table
python run_fused.py gray 1024 Pixel 8 deep           # unfused depth-7 circuit (ablation)
python prep_imageset.py
python run_fused.py gray 512 Convolution 8 fused --image imageset/camera_gray.png --c 40   # cutoff sweep
```

Each run prints one CSV line: `variant,mode,size,op,m,N,upload_MiB,download_MiB,client_enc_s,server_s,client_dec_s,SSI_o,SSI_r`
(`SSI_o` against the original, `SSI_r` against the same operation applied to the plaintext image; colour SSI is on the Y plane).

`results/` holds the measurements behind the paper (4 vCPU Intel Xeon @ 2.10 GHz, 15 GB RAM, TenSEAL 0.3.18):

| File | Content |
|---|---|
| `main_fused.csv` | All 28 configurations: bandwidth, mean client/server times over 5 runs (server s.d.), SSI_o, SSI_r |
| `timing_fused_5runs.csv` | The individual 5 timing runs |
| `ablation_unfused_depth7.csv` | Original unfused depth-7 circuit on the same machine (grayscale) |
| `imageset_512.csv` | 12-image test set at 512×512 |
| `cutoff_sweep_512_m8.csv` | Fidelity vs. number of retained coefficients c (6–64) |
| `raw_pixel_baseline_and_batching.txt` | Raw-pixel baseline and multi-image packing calculations |

**Convolution alignment.** For convolution, the client pads each plane by one pixel at the top/left as well as the bottom/right, so the reconstructed output aligns with the input (earlier versions were shifted by one pixel).

## Transciphering variant (Table 9)

`transciphering/` holds the Rubato-CKKS (RtF) comparison for colour images.

- `real_rubato.py` is the image front-end. It normalises RGB pixels to [-1, 1], tiles each channel with a 1-pixel halo and packs the tiles into Rubato words.
- `go_real_rubato/` holds the Go client and server. The client keeps all secrets, encrypts with Rubato128S and decrypts the returned CKKS ciphertexts. The server holds only public keys. It transciphers with HalfBoot and applies the pixel-wise or 3×3 operation.
- `MT-PRO/` is the lattigo v2 fork of the RtF framework (Apache 2.0, see `MT-PRO/Code/RTFLICENSE` and `NOTICE`). `go.mod` points to it. It cannot be cloned in this repository, so clone it locally before running the transciphering code.

Build with Go 1.23 (`go build ./client ./server`). Start the server, then run `RUBATO_TOKEN=... python real_rubato.py --size 256 --op convolution --save out.png`. The first run uploads the evaluation keys, which take tens of GB.

## Known limitations

- 1024×1024×3 with `m=8` needs TenSEAL's automatic multi-ciphertext chunking and does
  not reach the full 3× bandwidth saving that every other supported combination gets
  (still a real 25–33% saving vs. naive per-channel encryption). Use `m=16` at 1024px
  if the full 3× saving matters more than the smaller block size.
- 2048×2048×3 colour is not currently supported (2048×2048 grayscale is).

## License

Released under the MIT License — see [LICENSE](LICENSE).

## Acknowledgements

Based on the compression scheme and reference implementation from Mertens, Nicolas,
and Rovira's FHE image-processing paper and codebase (COSIC, KU Leuven / TII).
