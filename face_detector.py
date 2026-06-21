"""
face_detector.py
----------------
Face detection and alignment for the temporal deepfake detector.

Uses MTCNN (facenet-pytorch) when available for landmark-based alignment.
Falls back silently to a center crop if the library is not installed or
if no face is detected in a given frame.

Install:  pip install facenet-pytorch
"""

from PIL import Image
import torch


try:
    from facenet_pytorch import MTCNN as _MTCNN
    _HAS_MTCNN = True
except ImportError:
    _HAS_MTCNN = False


class FaceAligner:
    """
    Detect the primary (largest) face in a PIL frame, align it via
    MTCNN landmarks, and return a square PIL crop at a fixed resolution.

    If MTCNN is unavailable or detection fails for a frame, a center
    crop is returned so the pipeline never drops a frame silently.
    """

    def __init__(
        self,
        image_size: int = 224,
        margin: int = 30,
        device: str = "cpu",
    ):
        self.image_size = image_size

        if _HAS_MTCNN:
            self.detector = _MTCNN(
                image_size=image_size,
                margin=margin,
                keep_all=False,        # only the largest face
                select_largest=True,
                post_process=False,    # return uint8 tensor, not normalized float
                device=device,
            )
        else:
            print(
                "Warning: facenet-pytorch not installed. "
                "Using center-crop fallback (install with: pip install facenet-pytorch)."
            )
            self.detector = None

    def align(self, frame: Image.Image) -> Image.Image:
        """
        Returns a (image_size × image_size) PIL crop of the primary face.
        Falls back to a center crop if detection fails.
        """
        if self.detector is not None:
            try:
                face_tensor = self.detector(frame)  # (3, H, W) uint8 or None
                if face_tensor is not None:
                    arr = face_tensor.permute(1, 2, 0).byte().cpu().numpy()
                    return Image.fromarray(arr)
            except Exception:
                pass

        return self._center_crop(frame)

    def _center_crop(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        cropped = img.crop((left, top, left + side, top + side))
        return cropped.resize((self.image_size, self.image_size), Image.BILINEAR)
