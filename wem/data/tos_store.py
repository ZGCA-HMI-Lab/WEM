"""PyTorch TOS Connector-backed reads for precomputed WEM datasets."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch


@dataclass(frozen=True)
class TOSDataConfig:
    local_root: str
    tos_root: str
    region: str
    endpoint: str = ""
    reader: str = "sequential"
    buffer_mib: int = 8
    ak_env: str = "TOS_ACCESS_KEY"
    sk_env: str = "TOS_SECRET_KEY"

    def validate(self) -> None:
        uri = urlsplit(self.tos_root)
        if uri.scheme != "tos" or not uri.netloc or uri.query or uri.fragment:
            raise ValueError("tos_root must use the form tos://bucket/prefix")
        if not self.local_root or not self.region:
            raise ValueError("TOS reads require local_root and region")
        if self.reader not in {"direct", "sequential", "ranged"}:
            raise ValueError("TOS reader must be direct, sequential, or ranged")
        if self.buffer_mib < 1:
            raise ValueError("TOS buffer size must be at least 1 MiB")
        missing = [name for name in (self.ak_env, self.sk_env) if not os.environ.get(name)]
        if missing:
            raise ValueError(
                "Missing TOS credential environment variables: " + ", ".join(missing)
            )

    def object_url(self, path: str | Path) -> str:
        local_root = Path(os.path.abspath(self.local_root))
        relative = Path(os.path.abspath(path)).relative_to(local_root)
        return self.tos_root.rstrip("/") + "/" + relative.as_posix()


class TOSDataStore:
    """Lazily creates one native TOS client in each DataLoader worker."""

    def __init__(self, config: TOSDataConfig):
        config.validate()
        self.config = config
        self._pid: int | None = None
        self._client = None

    def __getstate__(self):
        return {"config": self.config, "_pid": None, "_client": None}

    def _ensure_client(self):
        if self._pid == os.getpid() and self._client is not None:
            return self._client

        from tostorchconnector import CredentialProvider, TosCheckpoint, TosClientConfig

        self._client = TosCheckpoint(
            region=self.config.region,
            endpoint=self.config.endpoint or None,
            cred=CredentialProvider(
                os.environ[self.config.ak_env],
                os.environ[self.config.sk_env],
            ),
            client_conf=TosClientConfig(
                shared_prefetch_tasks=2,
                max_retry_count=3,
            ),
            use_native_client=True,
        )
        self._pid = os.getpid()
        return self._client

    def _open_reader(self, path: str | Path):
        from tostorchconnector import ReaderType

        reader_type = getattr(ReaderType, self.config.reader.upper())
        return self._ensure_client().reader(
            self.config.object_url(path),
            reader_type=reader_type,
            buffer_size=self.config.buffer_mib * 1024**2,
        )

    def load_torch(self, path: str | Path):
        with self._open_reader(path) as reader:
            source = io.BytesIO(reader.read()) if self.config.reader == "direct" else reader
            return torch.load(source, map_location="cpu", weights_only=True)

    def load_npz_array(self, path: str | Path, key: str) -> np.ndarray:
        with self._open_reader(path) as reader:
            payload = io.BytesIO(reader.read())
        with np.load(payload) as archive:
            return np.asarray(archive[key])

    def close(self) -> None:
        if self._pid == os.getpid() and self._client is not None:
            self._client.close()
        self._client = None
        self._pid = None
