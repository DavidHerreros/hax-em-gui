"""Per-layer exports into the run's 3DViewer folder (subset metadata, average volume, maps).

Extracted from server.py. The decoder is passed in; xmipp_metadata is imported
lazily so importing this module stays cheap.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotation only — the decoder instance is passed in
    from server import Decoder

class Exporter:
    """Writes per-layer outputs (subset metadata, average-latent volume, decoded maps)
    into ``out_dir``, one folder per layer. Only available when the viewer is launched
    from a job (and, for particle metadata, with a row-aligned `--metadata`)."""

    def __init__(self, decoder: Decoder, metadata: str | None, out_dir: str | None) -> None:
        self.decoder = decoder
        self.metadata_path = metadata
        self.out_dir = Path(out_dir).expanduser() if out_dir else None
        self._md = None  # lazy XmippMetaData

    @property
    def available(self) -> bool:
        return self.out_dir is not None

    def _folder(self, name: str) -> tuple[Path, str]:
        import re
        if self.out_dir is None:
            raise RuntimeError("export needs a run folder (open the viewer from a job)")
        safe = re.sub(r"[^\w.-]+", "_", str(name)).strip("_") or "layer"
        folder = self.out_dir / safe
        folder.mkdir(parents=True, exist_ok=True)
        return folder, safe

    def save_map(self, name: str, index: int, order: int, first: bool) -> dict:
        """Decode one state of a layer and write it; called once per map, so the GPU
        holds one map at a time and the caller can stop between two of them.
        ``maps.csv`` lists what was written (state, particle row, latent)."""
        import csv
        from xmipp_metadata.image_handler import ImageHandler

        if not 0 <= index < self.decoder.total:
            raise RuntimeError(f"state {index} is out of range")
        folder, safe = self._folder(name)
        listing = folder / "maps.csv"
        if first and listing.exists():               # a new save replaces the old set
            with listing.open(newline="") as fh:
                for row in csv.DictReader(fh):
                    (folder / Path(row["file"]).name).unlink(missing_ok=True)
            listing.unlink()
        n = self.decoder.landscape.n
        latent = self.decoder._latent(index)
        what = f"state_{index:06d}" if index < n else f"center_{index - n + 1:02d}"
        fname = f"{safe}_{order:03d}_{what}.mrc"
        vol = self.decoder._cache.get(index)
        if vol is None:
            vol = self.decoder._decode_latent(latent)
        ImageHandler().write(vol, str(folder / fname), overwrite=True,
                             sr=getattr(self.decoder, "sr", 1.0))
        new = not listing.exists()
        with listing.open("a", newline="") as fh:
            out = csv.writer(fh)
            if new:
                out.writerow(["file", "state", "particle_row"] + [f"z{j}" for j in range(len(latent))])
            row = int(self.decoder.landscape.rows[index]) if index < n else ""
            out.writerow([fname, index if index < n else "", row] + [f"{float(v):.6g}" for v in latent])
        return {"folder": str(folder), "file": fname}

    def _md_table(self):
        if self._md is None and self.metadata_path:
            from xmipp_metadata.metadata import XmippMetaData
            self._md = XmippMetaData(self.metadata_path)
        return self._md

    def save_layer(self, name: str, indices: list[int], fmt: str) -> dict:
        import numpy as np
        from xmipp_metadata.image_handler import ImageHandler

        folder, safe = self._folder(name)
        idx = [int(i) for i in indices if 0 <= int(i) < self.decoder.total]
        if not idx:
            raise RuntimeError("layer has no valid states to save")
        files: list[str] = []

        # volume decoded from the average latent of the whole layer
        avg = np.mean([self.decoder._latent(i) for i in idx], axis=0)
        vol = self.decoder._decode_latent(avg)
        vol_name = f"{safe}_average.mrc"
        # sr known once the decoder has loaded its network (decoding above did).
        ImageHandler().write(vol, str(folder / vol_name), overwrite=True,
                             sr=getattr(self.decoder, "sr", 1.0))
        files.append(vol_name)

        # subset metadata for the real particles in the layer (centroids have no row)
        real = [i for i in idx if i < self.decoder.landscape.n]
        n_particles = 0
        md = self._md_table()
        if md is not None and real:
            ext = fmt if fmt in {"xmd", "star", "cs"} else "xmd"
            from xmipp_metadata.metadata import XmippMetaData
            sub = XmippMetaData()
            # `real` addresses the landscape, which a filter renumbers; the metadata never
            # moves. This map is what keeps an exported subset pointing at the particles it
            # claims to be — it is the whole reason filtering lives here rather than in a
            # `filtered_latents.npy`, which renumbers from zero and saves no way back.
            rows = self.decoder.landscape.rows[real]
            sub.table = md.table.iloc[rows].reset_index(drop=True)
            md_name = f"{safe}.{ext}"
            sub.write(str(folder / md_name))
            files.append(md_name)
            n_particles = len(real)
        return {"folder": str(folder), "files": files, "n": len(idx), "n_particles": n_particles}

def _parse_seeds(seeds: str) -> list[int] | None:
    """"3,17,42" -> [3, 17, 42]; empty or malformed -> None (i.e. unseeded KMeans)."""
    if not seeds.strip():
        return None
    try:
        return [int(x) for x in seeds.split(",") if x.strip() != ""]
    except ValueError:
        return None
