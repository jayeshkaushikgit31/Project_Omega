"""Write the 12-image test set used in the paper (scikit-image data module, centre-cropped and
resized to 512x512) into imageset/. Run once; then e.g.
    python run_fused.py gray 512 Convolution 8 fused --image imageset/camera_gray.png
"""
import os, cv2, skimage.data as d
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imageset"); os.makedirs(OUT, exist_ok=True)
COLOUR = ["astronaut", "coffee", "chelsea", "rocket", "immunohistochemistry", "retina", "hubble_deep_field"]
GRAY = ["camera", "moon", "brick", "grass", "gravel"]
def sq(im, s=512):
    h, w = im.shape[:2]; k = min(h, w); y, x = (h - k) // 2, (w - k) // 2
    return cv2.resize(im[y:y + k, x:x + k], (s, s), interpolation=cv2.INTER_AREA)
for n in COLOUR:
    im = sq(getattr(d, n)())
    cv2.imwrite(f"{OUT}/{n}_rgb.png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    cv2.imwrite(f"{OUT}/{n}_gray.png", cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))
for n in GRAY:
    cv2.imwrite(f"{OUT}/{n}_gray.png", sq(getattr(d, n)()))
print("wrote", len(os.listdir(OUT)), "images to", OUT)
