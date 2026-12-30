"""Persistent face embedding gallery with unknown-face rejection."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .exceptions import GalleryError, IdentityNotFoundError

DEFAULT_GALLERY_PATH = Path(__file__).resolve().parent.parent / "data" / "gallery.npz"
DEFAULT_THRESHOLD = 0.363  # Official OpenCV SFace cosine similarity threshold.
UNKNOWN_LABEL = "Unknown"


def l2_normalize(embedding: np.ndarray) -> np.ndarray:
    """Flatten and L2-normalize a 1-D embedding vector."""
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vec.size == 0:
        raise GalleryError("Embedding vector is empty.")
    if not np.all(np.isfinite(vec)):
        raise GalleryError("Embedding vector contains NaN or Inf values.")
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise GalleryError("Embedding vector has zero norm.")
    return vec / norm


@dataclass(frozen=True)
class MatchResult:
    """Outcome of matching one probe embedding against the gallery."""

    name: str
    is_known: bool
    similarity: float
    second_best_similarity: float
    threshold: float
    reason: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "is_known": self.is_known,
            "similarity": round(self.similarity, 4),
            "second_best_similarity": round(self.second_best_similarity, 4),
            "threshold": round(self.threshold, 4),
            "reason": self.reason,
        }


class FaceGallery:
    """Stores L2-normalized face embeddings per identity and matches via cosine similarity."""

    def __init__(self) -> None:
        self._embeddings: Dict[str, np.ndarray] = {}
        self._metadata: Dict[str, Dict[str, object]] = {}

    def __len__(self) -> int:
        return len(self._embeddings)

    @property
    def identities(self) -> List[str]:
        return sorted(self._embeddings.keys())

    @property
    def total_embeddings(self) -> int:
        return sum(int(arr.shape[0]) for arr in self._embeddings.values())

    def register(
        self,
        name: str,
        embeddings: Sequence[np.ndarray] | np.ndarray,
        *,
        replace: bool = False,
        source: str = "",
    ) -> int:
        """Add one or more embeddings for an identity and return its total sample count."""
        clean_name = name.strip()
        if not clean_name:
            raise GalleryError("Identity name must not be empty.")
        if clean_name.lower() == UNKNOWN_LABEL.lower():
            raise GalleryError(f"'{UNKNOWN_LABEL}' is reserved and cannot be registered.")

        if isinstance(embeddings, np.ndarray) and embeddings.ndim == 1:
            raw_list = [embeddings]
        elif isinstance(embeddings, np.ndarray) and embeddings.ndim == 2:
            raw_list = [embeddings[i] for i in range(embeddings.shape[0])]
        else:
            raw_list = list(embeddings)

        if not raw_list:
            raise GalleryError(f"No embeddings provided for identity '{clean_name}'.")

        normalized = np.stack([l2_normalize(vec) for vec in raw_list], axis=0)

        if clean_name in self._embeddings and not replace:
            existing = self._embeddings[clean_name]
            if existing.shape[1] != normalized.shape[1]:
                raise GalleryError(
                    f"Embedding dimension mismatch for '{clean_name}': "
                    f"gallery uses {existing.shape[1]}, got {normalized.shape[1]}."
                )
            self._embeddings[clean_name] = np.concatenate([existing, normalized], axis=0)
        else:
            for other_name, other_arr in self._embeddings.items():
                if other_name != clean_name and other_arr.shape[1] != normalized.shape[1]:
                    raise GalleryError(
                        f"Embedding dimension mismatch: gallery uses {other_arr.shape[1]}, "
                        f"got {normalized.shape[1]}."
                    )
            self._embeddings[clean_name] = normalized

        self._metadata[clean_name] = {
            "samples": int(self._embeddings[clean_name].shape[0]),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "last_source": source,
        }
        return int(self._embeddings[clean_name].shape[0])

    def remove(self, name: str) -> None:
        """Delete an identity from the gallery."""
        clean_name = name.strip()
        if clean_name not in self._embeddings:
            raise IdentityNotFoundError(f"Identity '{clean_name}' is not in the gallery.")
        del self._embeddings[clean_name]
        self._metadata.pop(clean_name, None)

    def info(self) -> List[Dict[str, object]]:
        """Return summary metadata for every registered identity."""
        return [
            {
                "name": name,
                "samples": int(self._embeddings[name].shape[0]),
                "embedding_dim": int(self._embeddings[name].shape[1]),
                "updated_at": self._metadata.get(name, {}).get("updated_at", ""),
                "last_source": self._metadata.get(name, {}).get("last_source", ""),
            }
            for name in self.identities
        ]

    def match(
        self,
        embedding: np.ndarray,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        min_margin: float = 0.0,
    ) -> MatchResult:
        """Match a probe embedding against all registered identities.

        For each identity, we take the maximum cosine similarity across its stored
        embeddings (nearest-sample matching), which preserves distinct poses better
        than naive centroid averaging.
        """
        if not self._embeddings:
            return MatchResult(
                name=UNKNOWN_LABEL,
                is_known=False,
                similarity=0.0,
                second_best_similarity=0.0,
                threshold=threshold,
                reason="empty_gallery",
            )

        probe = l2_normalize(embedding)
        per_identity_scores: List[tuple[str, float]] = []
        for name, matrix in self._embeddings.items():
            if matrix.shape[1] != probe.shape[0]:
                raise GalleryError(
                    f"Embedding dimension mismatch: gallery uses {matrix.shape[1]}, "
                    f"probe has {probe.shape[0]}."
                )
            score = float(np.max(matrix @ probe))
            per_identity_scores.append((name, score))

        per_identity_scores.sort(key=lambda item: item[1], reverse=True)
        best_name, best_score = per_identity_scores[0]
        second_score = per_identity_scores[1][1] if len(per_identity_scores) > 1 else -1.0

        if best_score < threshold:
            return MatchResult(
                name=UNKNOWN_LABEL,
                is_known=False,
                similarity=best_score,
                second_best_similarity=second_score if len(per_identity_scores) > 1 else 0.0,
                threshold=threshold,
                reason="below_threshold",
            )

        if min_margin > 0.0 and len(per_identity_scores) > 1 and (best_score - second_score) < min_margin:
            return MatchResult(
                name=UNKNOWN_LABEL,
                is_known=False,
                similarity=best_score,
                second_best_similarity=second_score,
                threshold=threshold,
                reason="ambiguous_margin",
            )

        return MatchResult(
            name=best_name,
            is_known=True,
            similarity=best_score,
            second_best_similarity=second_score if len(per_identity_scores) > 1 else 0.0,
            threshold=threshold,
            reason="matched",
        )

    def save(self, path: Path | str = DEFAULT_GALLERY_PATH) -> Path:
        """Persist embeddings and metadata atomically to a .npz archive."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        payload: Dict[str, np.ndarray] = {}
        manifest: Dict[str, Dict[str, object]] = {}
        for idx, name in enumerate(self.identities):
            key = f"emb_{idx}"
            payload[key] = self._embeddings[name].astype(np.float32)
            manifest[name] = {
                "key": key,
                "meta": self._metadata.get(name, {}),
            }

        payload["__manifest__"] = np.array([json.dumps(manifest)], dtype=np.str_)

        fd, tmp_name = tempfile.mkstemp(prefix=".gallery_", suffix=".npz", dir=str(target.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open("wb") as handle:
                np.savez_compressed(handle, **payload)
            tmp_path.replace(target)
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            raise GalleryError(f"Failed to save gallery to {target}: {exc}") from exc
        return target

    @classmethod
    def load(cls, path: Path | str = DEFAULT_GALLERY_PATH) -> "FaceGallery":
        """Load a gallery archive from disk, returning an empty gallery if missing."""
        target = Path(path)
        gallery = cls()
        if not target.is_file():
            return gallery

        try:
            with np.load(str(target), allow_pickle=False) as data:
                if "__manifest__" not in data:
                    raise GalleryError(f"Gallery archive {target} is missing manifest metadata.")
                manifest = json.loads(str(data["__manifest__"][0]))
                for name, entry in manifest.items():
                    key = entry["key"]
                    if key not in data:
                        raise GalleryError(f"Gallery archive {target} is missing array '{key}'.")
                    arr = np.asarray(data[key], dtype=np.float32)
                    gallery._embeddings[name] = arr
                    gallery._metadata[name] = entry.get("meta", {})
        except GalleryError:
            raise
        except Exception as exc:
            raise GalleryError(f"Failed to load gallery from {target}: {exc}") from exc

        return gallery
