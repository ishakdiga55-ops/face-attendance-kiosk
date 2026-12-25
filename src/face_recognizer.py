import json
import os
import urllib.request
from typing import List, Optional, Tuple

import cv2
import numpy as np

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


class FaceRecognizer:
    def __init__(self, config: dict):
        face_cfg = config.get("face", {}) or {}
        self.model_dir = face_cfg.get("model_dir", "models")
        self.db_path = face_cfg.get("db_path", "faces_db/embeddings.json")
        self.threshold = float(face_cfg.get("match_threshold", 0.363))

        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)

        self.det_path = os.path.join(
            self.model_dir, "face_detection_yunet_2023mar.onnx"
        )
        self.rec_path = os.path.join(
            self.model_dir, "face_recognition_sface_2021dec.onnx"
        )
        self._download_if_missing(YUNET_URL, self.det_path)
        self._download_if_missing(SFACE_URL, self.rec_path)

        self.available = hasattr(cv2, "FaceDetectorYN") and hasattr(
            cv2, "FaceRecognizerSF"
        )
        self.detector = None
        self.recognizer = None
        if self.available:
            self.detector = cv2.FaceDetectorYN.create(
                self.det_path, "", (320, 320), 0.6, 0.3, 5000
            )
            self.recognizer = cv2.FaceRecognizerSF.create(self.rec_path, "")

        self.people: List[dict] = []
        self._load_db()

    @staticmethod
    def _download_if_missing(url: str, path: str):
        if os.path.exists(path) and os.path.getsize(path) > 10000:
            return
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            print(f"[FaceRecognizer] فشل التحميل {path}: {e}")

    def _load_db(self):
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.people = data if isinstance(data, list) else []
            except Exception:
                self.people = []

    def _save_db(self):
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.people, f, ensure_ascii=False, indent=2)

    def _detect_faces(self, img_bgr: np.ndarray):
        if not self.available or self.detector is None:
            return []
        h, w = img_bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img_bgr)
        if faces is None:
            return []
        return sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

    def _extract_feature(self, img_bgr: np.ndarray, face_row):
        try:
            aligned = self.recognizer.alignCrop(img_bgr, face_row)
            return self.recognizer.feature(aligned)
        except Exception:
            return None

    def enroll(self, name: str, role: str, img_bgr: np.ndarray) -> Tuple[bool, str]:
        if not self.available:
            return False, "OpenCV contrib غير متوفر."
        faces = self._detect_faces(img_bgr)
        if not faces:
            return False, "لم يتم العثور على وجه واضح."
        feature = self._extract_feature(img_bgr, faces[0])
        if feature is None:
            return False, "تعذر استخراج بصمة الوجه."

        name = name.strip()
        role = role.strip() or "موظف"
        existing = next((p for p in self.people if p.get("name") == name), None)
        feat_list = feature.flatten().astype(float).tolist()

        if existing:
            existing["role"] = role
            existing.setdefault("features", []).append(feat_list)
            existing["features"] = existing["features"][-3:]
        else:
            self.people.append({"name": name, "role": role, "features": [feat_list]})

        self._save_db()
        return True, f"✅ تم حفظ وجه {name} بنجاح."

    def recognize(self, img_bgr: np.ndarray) -> Optional[dict]:
        if not self.available or not self.people:
            return None
        faces = self._detect_faces(img_bgr)
        if not faces:
            return None

        feature = self._extract_feature(img_bgr, faces[0])
        if feature is None:
            return None

        best_name, best_role, best_score = "غير معروف", "", -1.0
        for person in self.people:
            for saved in person.get("features", []):
                arr = np.array(saved, dtype=np.float32)
                try:
                    score = float(
                        self.recognizer.match(
                            feature, arr, cv2.FaceRecognizerSF_FR_COSINE
                        )
                    )
                except Exception:
                    score = -1.0
                if score > best_score:
                    best_score = score
                    best_name = person.get("name", "غير معروف")
                    best_role = person.get("role", "")

        known = best_score >= self.threshold
        return {
            "name": best_name if known else "غير معروف",
            "role": best_role if known else "",
            "known": known,
            "score": best_score,
        }

    def list_people(self) -> List[dict]:
        return [
            {"الاسم": p.get("name", ""), "الوظيفة": p.get("role", "موظف"), "عدد البصمات": len(p.get("features", []))}
            for p in self.people
        ]

    def delete_person(self, name: str):
        self.people = [p for p in self.people if p.get("name") != name]
        self._save_db()