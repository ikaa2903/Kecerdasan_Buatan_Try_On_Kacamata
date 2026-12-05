
import threading

import cv2
import virtual_tryon as vt

try:
    from streamlit_webrtc import VideoProcessorBase
except Exception:
    VideoProcessorBase = object


class TryOnProcessor(VideoProcessorBase):

    def __init__(self, detector=None):
        self.detector = detector or vt.FaceDetector()
        self.smooth = vt.Smoother()

        self._lock = threading.Lock()

        self._rgba = None
        self._skala = 1.0
        self._geser = 0.0
        self._mentah = None

        self.ada_wajah = False
        self.error_terakhir = None
        self.jumlah_frame = 0

    def atur(self, rgba, skala, geser):
        with self._lock:
            self._rgba = rgba
            self._skala = float(skala)
            self._geser = float(geser)

    def frame_terakhir(self):
        with self._lock:
            if self._mentah is None:
                return None

            return self._mentah.copy()

    def status(self):
        with self._lock:
            return {
                "ada_wajah": self.ada_wajah,
                "error": self.error_terakhir,
                "jumlah_frame": self.jumlah_frame,
            }

    def proses(self, img):

        with self._lock:
            rgba = self._rgba
            skala = self._skala
            geser = self._geser

            self._mentah = img.copy()
            self.jumlah_frame += 1

        try:
            lm, _, _ = self.detector.detect(img)
            error = None

        except Exception as e:
            lm = None
            error = f"{type(e).__name__}: {str(e)}"

        ada_wajah = lm is not None

        with self._lock:
            self.ada_wajah = ada_wajah
            self.error_terakhir = error

        view = img.copy()

        if lm is None:

            self.smooth.prev = None

            pesan = (
                "Wajah tidak terdeteksi"
                if error is None
                else "Kesalahan deteksi wajah"
            )

            cv2.putText(
                view,
                pesan,
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        elif rgba is not None:

            try:
                geo = self.smooth(
                    vt.fit_geometry(
                        lm,
                        img.shape[1],
                        img.shape[0],
                        skala,
                        geser,
                    )
                )

                view, _ = vt.overlay_frame(
                    img,
                    rgba,
                    geo,
                )

            except Exception as e:

                with self._lock:
                    self.error_terakhir = (
                        f"{type(e).__name__}: {str(e)}"
                    )

                self.smooth.prev = None

                cv2.putText(
                    view,
                    "Gagal memasang bingkai",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

        return view

    def recv(self, frame):
        import av

        img = cv2.flip(
            frame.to_ndarray(format="bgr24"),
            1,
        )

        hasil = self.proses(img)

        return av.VideoFrame.from_ndarray(
            hasil,
            format="bgr24",
        )
