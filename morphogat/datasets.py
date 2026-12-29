import csv
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csc_matrix

from .experiment import SECTIONS


def fetch(root):
    with Path(__file__).with_name("sources.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            path = root / Path(row["path"]).name
            tmp = path.with_suffix(path.suffix + ".partial")
            if not path.exists():
                print("Downloading", path.name, flush=True)
                with urlopen(row["url"], timeout=180) as response, tmp.open(
                    "wb"
                ) as out:
                    shutil.copyfileobj(response, out)
            source = path if path.exists() else tmp
            digest = hashlib.sha256()
            with source.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch for {source}")
            if source == tmp:
                tmp.replace(path)


def describe_patch(patch):
    rgb = np.asarray(patch, dtype=np.float32) / 255.0
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2:
        raise ValueError("Expected an RGB patch with both dimensions >= 2")
    pixels = rgb.reshape(-1, 3)
    gray = rgb.mean(axis=2)
    dy, dx = np.gradient(gray)
    summary = [pixels.mean(axis=0), pixels.std(axis=0)]
    summary += [np.percentile(pixels, q, axis=0) for q in (10, 50, 90)]
    summary += [np.array([np.hypot(dx, dy).mean(), (gray < 0.92).mean()])]
    summary += [
        np.histogram(pixels[:, c], bins=16, range=(0, 1))[0] / len(pixels)
        for c in range(3)
    ]
    return np.concatenate(summary).astype(np.float32)


def convert(root, name):
    with h5py.File(root / (name + "_filtered_feature_bc_matrix.h5")) as h:
        m = h["matrix"]
        mat = csc_matrix(
            (m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:]
        ).T.tocsr()
        ids = m["features/id"].asstr()[:].astype(str)
        symbols = m["features/name"].asstr()[:].astype(str)
        r = m["features/feature_type"].asstr()[:] == "Gene Expression"
        bc = m["barcodes"].asstr()[:].astype(str)
        if len(set(bc)) != len(bc):
            raise ValueError("Duplicate spot identifiers")
    a = mat[:, r].astype("float32")
    lib = np.asarray(a.sum(1)).ravel()
    mt = np.asarray(a[:, np.char.startswith(symbols[r], "MT-")].sum(1)).ravel()
    mask = (lib > 0) & (a.getnnz(axis=1) >= 700) & (mt / np.maximum(lib, 1) <= 0.35)
    adt = pd.DataFrame(mat[:, ~r].toarray(), columns=ids[~r])
    adt["PTPRC"] = adt.PTPRC_1 + adt.PTPRC_2
    panel = sorted(
        n
        for n in adt
        if not n.startswith(("mouse_", "rat_", "NG_"))
        and n
        not in ("PTPRC_1", "PTPRC_2", "PCNA", "VIM", "ICOS", "TMEM173", "ITGA2", "MICA")
    )
    if len(panel) != 28:
        raise ValueError("Unexpected protein panel")
    bc = bc[mask]
    with tarfile.open(root / (name + "_spatial.tar.gz")) as t:

        def get(fn):
            member = t.getmember("spatial/" + fn)
            if not member.isfile():
                raise ValueError(fn)
            return t.extractfile(member)

        pos = pd.read_csv(get("tissue_positions.csv")).set_index("barcode").loc[bc]
        scale = json.load(get("scalefactors_json.json"))["tissue_hires_scalef"]
        img = Image.open(io.BytesIO(get("tissue_hires_image.png").read())).convert(
            "RGB"
        )
    xy = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy() * scale
    if not (np.isfinite(xy).all() and pos.index.is_unique):
        raise ValueError("Invalid spot coordinates")
    ok = ((xy >= 0) & (xy < img.size)).all(1)
    if ok.mean() <= 0.9:
        raise ValueError("Check image registration")
    mask[mask.copy()] = ok
    xy = xy[ok]
    bc = bc[ok]
    canvas = Image.new("RGB", (img.width + 64, img.height + 64), "white")
    canvas.paste(img, (32, 32))
    feats = []
    for x, y in np.floor(xy + 0.5).astype(int):
        patch = canvas.crop((x, y, x + 64, y + 64))
        feats.append(describe_patch(patch))
    genes = symbols[r].copy().astype("<U80")
    dup = pd.Index(genes).duplicated(False)
    genes[dup] = np.char.add(np.char.add(genes[dup], "__"), ids[r][dup])
    if len(set(genes)) != len(genes):
        raise ValueError("Duplicate gene identifiers")
    np.savez(
        root / (name + ".npz"),
        counts=a[mask].toarray(),
        genes=genes,
        spot_ids=bc,
        spatial=xy,
        image_features=np.array(feats),
        image_valid=np.ones(len(bc), bool),
        protein=adt.loc[mask, panel].to_numpy("float32"),
        proteins=np.array(panel),
    )
    return dict(
        section=name,
        input_spots=len(mask),
        qc_rna=len(ok),
        outside=int(sum(~ok)),
        scored=len(bc),
    )


def prepare_data(root):
    root.mkdir(parents=True, exist_ok=True)
    fetch(root)
    rows = [convert(root, name) for name in SECTIONS]
    pd.DataFrame(rows).to_csv(root / "qc.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
