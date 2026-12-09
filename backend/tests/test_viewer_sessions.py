"""Viewer sessions, PCA-axis clustering and the layer random walk.

Run with pytest, or directly:  python backend/tests/test_viewer_sessions.py
(needs the hax env: numpy + scikit-learn + fastapi; no JAX — the decoder is faked)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hax_gui" / "viewer_app"))

from landscape import Landscape, random_walk  # noqa: E402
from sessions import SessionError, SessionStore  # noqa: E402


def _latents(n=600, dim=6, seed=0):
    rng = np.random.default_rng(seed)
    scale = np.array([5.0, 2.0, 1.0, 0.5, 0.3, 0.2][:dim])
    return (rng.normal(size=(n, dim)) * scale).astype(np.float32)


# --------------------------------------------------------------------------
# PCA-axis clustering
# --------------------------------------------------------------------------
def test_pca_bins_are_even_slices_and_centres_lie_on_the_axis():
    ls = Landscape(_latents())
    labels, centres, cpca, centre_t = ls.pca_bins(0, 8)
    assert labels.shape == (ls.n,) and labels.min() == 0 and labels.max() == 7
    # equal-width: the centres are evenly spaced along the component
    assert np.allclose(np.diff(centre_t), np.diff(centre_t)[0])
    # every other component is zero in PCA coordinates
    assert np.allclose(np.delete(cpca, 0, axis=1), 0) and np.allclose(cpca[:, 0], centre_t)
    # a centre is mean + t * axis: projecting it back gives exactly those coordinates
    back = (centres - ls._pca_mean) @ ls._pca_comp.T
    assert np.allclose(back, cpca, atol=1e-3)
    # states are binned by their own score
    t = ls.pca[:, 0]
    assert np.all(t[labels == 0].max() <= t[labels == 7].min())


def test_pca_bins_tails_join_the_end_bins():
    lat = _latents()
    lat[0, 0] = 500.0                       # one far outlier along the main axis
    ls = Landscape(lat)
    labels, _c, _p, _t = ls.pca_bins(0, 5)
    counts = np.bincount(labels, minlength=5)
    assert counts.min() > 0                 # the outlier did not empty the bins
    assert labels[0] in (0, 4)


def test_pca_bins_with_a_reduced_display_space_stay_decodable():
    full = _latents(dim=6)
    reduced = full[:, :3] * 2.0             # a linear image of the first three dims
    ls = Landscape(reduced, decode=full)
    _l, centres, _p, _t = ls.pca_bins(0, 4)
    assert centres.shape == (4, 6) and np.all(np.isfinite(centres))


def test_max_k_limits_every_clustering():
    ls = Landscape(_latents())
    ls.max_k = 7
    assert ls.pca_bins(0, 50)[1].shape[0] == 7
    assert len(np.unique(ls.clusters(50))) <= 7


def test_bin_centre_coords_per_embedding():
    ls = Landscape(_latents())
    _l, centres, cpca, _t = ls.pca_bins(1, 4)
    assert np.allclose(ls.bin_centre_coords("pca", 1, 4), cpca)
    assert np.allclose(ls.bin_centre_coords("latent", 1, 4), centres, atol=1e-3)


# --------------------------------------------------------------------------
# random walk
# --------------------------------------------------------------------------
def test_random_walk_visits_each_state_once_and_stays_local():
    lat = _latents(n=100)
    order = random_walk(lat, np.random.default_rng(1))
    assert sorted(order) == list(range(100))
    hops = np.linalg.norm(np.diff(lat[order], axis=0), axis=1).mean()
    shuffled = np.random.default_rng(2).permutation(100)
    jumps = np.linalg.norm(np.diff(lat[shuffled], axis=0), axis=1).mean()
    assert hops < 0.7 * jumps
    assert order != random_walk(lat, np.random.default_rng(3))


# --------------------------------------------------------------------------
# session store
# --------------------------------------------------------------------------
def test_session_store_roundtrip_rename_delete():
    with tempfile.TemporaryDirectory() as tmp:
        store = SessionStore(Path(tmp) / "viewer_sessions")
        assert store.list() == []
        a = store.save(None, "  open vs closed ", {"layers": [1, 2]}, {"layers": 2},
                       {"rows": np.arange(5), "extra": np.ones((2, 3), np.float32)})
        assert a["name"] == "open vs closed"
        assert store.state(a["id"]) == {"layers": [1, 2]}
        assert np.array_equal(store.arrays(a["id"])["rows"], np.arange(5))
        b = store.save(None, "second", {}, {})
        assert [m["id"] for m in store.list()] == [b["id"], a["id"]]      # newest first
        # overwrite keeps the name and id, and drops arrays that are no longer there
        again = store.save(a["id"], None, {"layers": []}, {})
        assert again["id"] == a["id"] and again["name"] == "open vs closed"
        assert store.arrays(a["id"]) == {}
        for bad in ("", "Second"):
            try:
                store.rename(a["id"], bad)
            except SessionError:
                pass
            else:
                raise AssertionError(f"name {bad!r} should be refused")
        assert store.rename(a["id"], "renamed")["name"] == "renamed"
        store.delete(b["id"])
        assert [m["name"] for m in store.list()] == ["renamed"]
        for bad in ("../x", "zzzz"):
            try:
                store.get(bad)
            except SessionError:
                pass
            else:
                raise AssertionError("a bad id should be refused")


# --------------------------------------------------------------------------
# the routes, on a decoder with no network
# --------------------------------------------------------------------------
def _app(tmp, latents):
    import server

    class FakeDecoder(server.Decoder):
        def __init__(self, lat):
            self.latents = lat
            self.landscape = Landscape(lat, decode=lat)
            self._cache, self._cache_order = {}, []
            self._icache, self._icache_order, self._icache_cap = {}, [], 16
            self._budget, self._box, self._decodes, self.extra = 1 << 30, 16, 0, []
            self.sr = 1.0

        def _ensure_model(self):
            pass

        def _decode_latent(self, latent, stride=1):
            g = np.zeros((16, 16, 16), np.float32)
            g[4:12, 4:12, 4:12] = 1.0 + float(latent[0]) * 0.01
            return g[::stride, ::stride, ::stride]

    dec = FakeDecoder(latents)
    return dec, server.build_app(dec, sessions_dir=str(Path(tmp) / "s"), max_clusters=12)


def test_routes_session_restores_filter_and_generated_states():
    from fastapi.testclient import TestClient

    with tempfile.TemporaryDirectory() as tmp:
        lat = _latents(n=400)
        dec, app = _app(tmp, lat)
        c = TestClient(app)
        meta = c.get("/api/landscape").json()
        assert meta["max_clusters"] == 12 and meta["sessions"] is True

        assert c.post("/api/filter", json={"thr": 1.0, "k": 10}).json()["filtered"]
        n_kept = dec.landscape.n
        rows = dec.landscape.rows.copy()
        d = c.get("/api/pcabins?pc=0&k=30").json()
        assert d["k"] == 12 and d["base"] == n_kept          # limited by max_clusters
        centres = np.stack(dec.extra)
        walk = c.post("/api/walk", json={"indices": list(range(50)), "seed": 4}).json()["indices"]
        assert sorted(walk) == list(range(50))
        coords = c.get("/api/centroid_coords?embed=pca&pc=0&k=30").json()["coords"]
        assert len(coords) == 12

        saved = c.post("/api/session/save", json={"name": "s1", "state": {"layers": ["x"]},
                                                    "summary": {"layers": 1}}).json()
        assert saved["summary"] == {"layers": 1, "n": n_kept, "n_all": 400}
        assert c.post("/api/session/save", json={"name": "s1", "state": {}}).status_code == 422

        # a new session resets the backend ...
        assert c.post("/api/session/open", json={"id": None}).json() == {"session": None, "state": None}
        assert dec.landscape.n == 400 and dec.extra == []
        # ... and opening the saved one puts both halves back
        got = c.post("/api/session/open", json={"id": saved["id"]}).json()
        assert got["state"] == {"layers": ["x"]} and got["session"]["name"] == "s1"
        assert np.array_equal(dec.landscape.rows, rows)
        assert np.allclose(np.stack(dec.extra), centres)
        assert c.get(f"/api/decode?index={n_kept + 3}").status_code == 200   # a centre decodes

        assert c.post("/api/session/rename", json={"id": saved["id"], "name": "s2"}).json()["name"] == "s2"
        assert [s["name"] for s in c.get("/api/sessions").json()["sessions"]] == ["s2"]
        assert c.post("/api/session/open", json={"id": "0" * 12}).status_code == 404


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)


def test_browser_made_files_come_back_as_attachments():
    from fastapi.testclient import TestClient

    with tempfile.TemporaryDirectory() as tmp:
        _, app = _app(tmp, np.random.default_rng(0).normal(size=(60, 4)).astype(np.float32))
        c = TestClient(app)
        r = c.post("/api/download?name=my map.png", content=b"\x89PNG", headers={"Content-Type": "image/png"})
        token = r.json()["token"]
        got = c.get(f"/api/download/{token}")
        assert got.content == b"\x89PNG" and got.headers["content-type"] == "image/png"
        assert got.headers["content-disposition"] == 'attachment; filename="my_map.png"'
        assert c.get(f"/api/download/{token}").status_code == 404
        assert c.post("/api/download?name=a.png", content=b"").status_code == 400


def test_an_edited_cluster_moves_its_centroid():
    from fastapi.testclient import TestClient

    with tempfile.TemporaryDirectory() as tmp:
        lat = _latents(n=300)
        dec, app = _app(tmp, lat)
        c = TestClient(app)
        base = c.get("/api/kmeans?k=4").json()["base"]
        other = dec.extra[0].copy()
        c.get(f"/api/decode?index={base + 1}")                      # cached from the old latent
        assert (base + 1) in dec._cache
        r = c.post("/api/centroid", json={"index": base + 1, "indices": [3, 7, 11, -1, 10 ** 6]})
        assert r.status_code == 200 and r.json()["n"] == 3
        assert np.allclose(dec.extra[1], lat[[3, 7, 11]].mean(0), atol=1e-6)
        assert np.array_equal(dec.extra[0], other) and (base + 1) not in dec._cache
        assert c.post("/api/centroid", json={"index": 5, "indices": [1, 2]}).status_code == 422
        assert c.post("/api/centroid", json={"index": base, "indices": []}).status_code == 422


def test_layer_maps_are_saved_one_by_one_beside_the_sessions():
    import csv
    from fastapi.testclient import TestClient

    with tempfile.TemporaryDirectory() as tmp:
        lat = _latents(n=300)
        dec, app = _app(tmp, lat)
        c = TestClient(app)
        assert c.get("/api/export_info").json()["folder"] == str(Path(tmp) / "3DViewer")
        base = c.get("/api/kmeans?k=3").json()["base"]
        for k, i in enumerate([7, 42, base + 1]):
            r = c.post("/api/save_map", json={"name": "My layer", "index": i, "order": k + 1, "first": k == 0})
            assert r.status_code == 200, r.text
        folder = Path(tmp) / "3DViewer" / "My_layer"
        rows = list(csv.DictReader((folder / "maps.csv").open()))
        assert [r["file"] for r in rows] == ["My_layer_001_state_000007.mrc", "My_layer_002_state_000042.mrc",
                                             "My_layer_003_center_02.mrc"]
        assert all((folder / r["file"]).exists() for r in rows)
        assert rows[1]["particle_row"] == "42" and rows[2]["state"] == ""
        assert np.isclose(float(rows[0]["z0"]), lat[7, 0], rtol=1e-4)
        # a new save replaces the old set
        c.post("/api/save_map", json={"name": "My layer", "index": 3, "order": 1, "first": True})
        assert sorted(p.name for p in folder.iterdir()) == ["My_layer_001_state_000003.mrc", "maps.csv"]
        assert c.post("/api/save_map", json={"name": "x", "index": 10 ** 6}).status_code == 400
