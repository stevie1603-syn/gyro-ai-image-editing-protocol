#!/usr/bin/env python3
"""GYRO Image Editing minimal workbench v0.2.

Commands:
  python gyro_img_workbench_v0_2.py copy ORIGINAL COPY
  python gyro_img_workbench_v0_2.py diffmap REF OTHER OUT.png [MASK [BAND]]
  python gyro_img_workbench_v0_2.py edit REF RESULT MASK [BAND]
  python gyro_img_workbench_v0_2.py compose REF CANDIDATE MASK OUT.png [--band BAND --feather-px N]
                                            [--calib-ring-px K [--calib-max T] [--calib-mode field|offset]]

Tone calibration (optional): the difference Candidate - REF is measured in a ring K just
outside M|F (read-only, inside P) and subtracted from the candidate only inside M|F.
field (default) = spatially varying, each side of the patch meets its own border;
offset = one value per channel. G5 is unaffected.

M = editable region. F = optional blend band. Protected = outside (M | F).
G4 measures changes ONLY inside M; G5 measures changes ONLY outside M|F.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rgba(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGBA")


def read_mask(path, size):
    with Image.open(path) as im:
        if im.size != size:
            raise ValueError(f"dimensioni maschera incompatibili: {path}: {im.size} != {size}")
        a = np.asarray(im.convert("L"))
        if not np.all((a == 0) | (a == 255)):
            raise ValueError(f"maschera non binaria: {path}: ammessi solo 0 e 255, normalizzare prima del congelamento")
        return a == 255


def masks(mask, band, size):
    M = read_mask(mask, size)
    if not np.any(M):
        raise ValueError("maschera M vuota")
    F = read_mask(band, size) if band else np.zeros_like(M, dtype=bool)
    if np.any(M & F):
        raise ValueError("la fascia F deve essere esterna e disgiunta da M")
    return M, F


def gate_copy(a, b):
    if sha256_file(a) == sha256_file(b):
        return {"L1": "PASS", "L2": "NOT_NEEDED", "detail": "byte-identical"}
    A, B = np.asarray(read_rgba(a)), np.asarray(read_rgba(b))
    identical = A.shape == B.shape and np.array_equal(A, B)
    return {
        "L1": "FAIL",
        "L2": "WARN" if identical else "FAIL",
        "detail": "same decoded pixels, different container" if identical else "different decoded pixels",
    }


def gate_edit(ref, res, mask, band=None):
    R, X = read_rgba(ref), read_rgba(res)
    if R.size != X.size:
        return {"G4": "FAIL", "G5": "FAIL", "error": "dimensioni delle immagini diverse"}
    M, F = masks(mask, band, R.size)
    diff = np.any(np.asarray(R) != np.asarray(X), axis=-1)
    changed_M = int(np.count_nonzero(diff & M))
    changed_F = int(np.count_nonzero(diff & F))
    changed_P = int(np.count_nonzero(diff & ~(M | F)))
    return {
        "G4": "PASS" if changed_M > 0 else "FAIL",
        "G5": "PASS" if changed_P == 0 else "FAIL",
        "pixel_cambiati_in_M": changed_M,
        "pixel_cambiati_in_F": changed_F,
        "pixel_cambiati_in_P": changed_P,
    }


def ring_mask(M, F, ring_px):
    """K = anello di ring_px pixel appena fuori da M|F. K sta tutto in P: si legge, non si scrive."""
    W = M | F
    grown = Image.fromarray(W.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * ring_px + 1))
    return (np.asarray(grown) > 127) & ~W


def _gauss(a, sigma):
    r = max(1, int(round(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    # mode="full" + taglio centrato: lunghezza invariata anche se il kernel supera l'immagine.
    conv = lambda v: np.convolve(v, k, mode="full")[r:r + v.size]
    a = np.apply_along_axis(conv, 0, a.astype(np.float32))
    return np.apply_along_axis(conv, 1, a)


def tone_field(delta, valid, W, ring_px, guide, range_sigma=8.0):
    """Campo di scarto variabile: misurato solo su K, portato dentro W seguendo la struttura.

    1) lo scarto C - R viene lisciato lungo l'anello (solo pixel validi di K);
    2) ogni pixel di W riceve la media dei valori di bordo, pesata per vicinanza
       (inverso del cubo della distanza) e per somiglianza di luminosità del candidato
       (guide): una superficie scura prende la correzione dal bordo scuro, una chiara dal chiaro.
    Nessuna iterazione: stesso input, stesso campo.
    Ritorna (campo per i pixel di W, numero di punti di bordo).
    """
    sigma = 2.5
    pad = int(round(3 * sigma)) + 2
    ys, xs = np.nonzero(W | valid)
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, W.shape[0])
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, W.shape[1])
    Kv, Wc, Dc = valid[y0:y1, x0:x1], W[y0:y1, x0:x1], delta[y0:y1, x0:x1]
    G = _gauss(guide[y0:y1, x0:x1], 1.5)
    weight = np.maximum(_gauss(Kv, sigma), 1e-6)
    smooth = np.stack([_gauss(Dc[..., c] * Kv, sigma) / weight for c in range(3)], axis=-1)
    near_px = min(8, ring_px)
    near = np.asarray(Image.fromarray(Wc.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * near_px + 1))) > 127
    edge = Kv & near
    m = int(np.count_nonzero(edge))
    if m < 32:
        raise ValueError(f"bordo di calibrazione insufficiente: {m} punti validi (minimo 32)")
    ey, ex = np.nonzero(edge)
    vals, gk = smooth[edge].astype(np.float32), G[edge]
    wy, wx = np.nonzero(Wc)
    gp = G[Wc]
    field = np.empty((wy.size, 3), dtype=np.float32)
    step = 2048
    for i in range(0, wy.size, step):
        d2 = ((wy[i:i + step, None] - ey[None, :]) ** 2 + (wx[i:i + step, None] - ex[None, :]) ** 2).astype(np.float32)
        w = 1.0 / np.maximum(d2, 1.0) ** 1.5
        w = w * (np.exp(-((gp[i:i + step, None] - gk[None, :]) ** 2) / (2.0 * range_sigma ** 2)) + 1e-3)
        field[i:i + step] = (w @ vals) / w.sum(axis=1, keepdims=True)
    return field, m


def tone_calibrate(R, C, M, F, ring_px, max_abs=None, mode="field", spread_warn=None):
    """Calibrazione tonale deterministica del candidato.

    Misura lo scarto C - R nell'anello K, dove R contiene solo pixel originali, e lo
    sottrae al candidato SOLO dentro M|F. Alpha non viene toccato.
    mode="field": scarto variabile, ogni lato della patch si raccorda al proprio bordo.
    mode="offset": un solo scarto per canale (mediana su K).
    Ritorna (candidato calibrato float32, record di evidenza).
    """
    if ring_px is None or int(ring_px) != ring_px or ring_px < 1:
        raise ValueError("--calib-ring-px deve essere un intero >= 1")
    ring_px = int(ring_px)
    K = ring_mask(M, F, ring_px)
    A = np.asarray(R, dtype=np.float32)
    B = np.array(C, dtype=np.float32)
    # Pixel saturati falsano la misura: fuori dalla statistica.
    lo, hi = 2.0, 253.0
    valid = K & np.all((A[..., :3] > lo) & (A[..., :3] < hi) & (B[..., :3] > lo) & (B[..., :3] < hi), axis=-1)
    n = int(np.count_nonzero(valid))
    if n < 256:
        raise ValueError(f"anello di calibrazione insufficiente: {n} pixel validi (minimo 256)")
    delta = B[..., :3] - A[..., :3]
    offset = np.median(delta[valid], axis=0)
    if mode not in ("field", "offset"):
        raise ValueError("--calib-mode deve essere field oppure offset")
    if mode == "offset" and spread_warn is None:
        raise ValueError("--calib-mode offset richiede --calib-spread-warn: la soglia di dispersione va dichiarata")
    if mode == "offset" and max_abs is not None and float(np.max(np.abs(offset))) > max_abs:
        raise ValueError(
            f"scarto tonale {[round(float(v), 2) for v in offset]} oltre il limite dichiarato {max_abs}: "
            "candidato da rigenerare, non da calibrare"
        )
    # Diagnostica: lo scarto è uniforme attorno alla patch? Mediane residue per settore (alto/destra/basso/sinistra).
    ys, xs = np.nonzero(valid)
    my, mx = np.nonzero(M)
    ang = np.arctan2(ys - my.mean(), xs - mx.mean())
    sector = np.floor(((ang + np.pi / 4) % (2 * np.pi)) / (np.pi / 2)).astype(int)
    residual = delta[valid] - offset
    meds = [np.median(residual[sector == s], axis=0) for s in range(4) if np.count_nonzero(sector == s) >= 64]
    spread = float(np.max(np.ptp(np.stack(meds), axis=0))) if len(meds) >= 2 else None
    W = M | F
    field_info = {}
    if mode == "field":
        field, points = tone_field(delta, valid, W, ring_px, B[..., :3].mean(axis=-1))
        peak = float(np.max(np.abs(field)))
        if max_abs is not None and peak > max_abs:
            raise ValueError(
                f"scarto tonale di picco {round(peak, 2)} oltre il limite dichiarato {max_abs}: "
                "candidato da rigenerare, non da calibrare"
            )
        B[W, :3] = np.clip(B[W, :3] - field, 0.0, 255.0)
        field_info = {
            "punti_bordo": points,
            "guida": "luminanza del candidato, range_sigma 8.0",
            "campo_min_RGB": [round(float(v), 3) for v in field.min(axis=0)],
            "campo_max_RGB": [round(float(v), 3) for v in field.max(axis=0)],
        }
    else:
        B[W, :3] = np.clip(B[W, :3] - offset, 0.0, 255.0)
    record = {
        "modo": mode,
        "ring_px": ring_px,
        "K_pixel_validi": n,
        "K_sha256": hashlib.sha256(np.packbits(K).tobytes()).hexdigest(),
        "scarto_mediano_RGB": [round(float(v), 3) for v in offset],
        "dispersione_settori": None if spread is None else round(spread, 3),
        "nota": "dispersione_settori alta = scarto non uniforme: il modo offset non lo corregge, il modo field si",
    }
    record.update(field_info)
    warn = mode == "offset" and spread is not None and spread > spread_warn
    record["soglia_dispersione"] = spread_warn
    record["T1"] = "WARN" if warn else "PASS"
    if warn:
        record["T1_nota"] = "dispersione oltre soglia: scarto non uniforme, usare --calib-mode field"
    return B, record


def compose(ref, candidate, mask, out, band=None, feather_px=None, calib_ring_px=None, calib_max=None,
            calib_mode="field", calib_spread_warn=None):
    source_paths = {Path(p).resolve() for p in (ref, candidate, mask, band) if p}
    out_path = Path(out)
    if out_path.suffix.lower() != ".png":
        raise ValueError("l'output verificabile deve essere PNG lossless")
    if out_path.resolve() in source_paths:
        raise ValueError("l'output non può sovrascrivere originale, candidato o maschere")
    R, C = read_rgba(ref), read_rgba(candidate)
    if R.size != C.size:
        raise ValueError("candidato non allineato: dimensioni diverse; richiede una patch registrata")
    M, F = masks(mask, band, R.size)
    if band and (feather_px is None or feather_px <= 0):
        raise ValueError("per una fascia F indicare esplicitamente --feather-px > 0")
    if not band and feather_px is not None:
        raise ValueError("--feather-px richiede --band")
    if band:
        softened = Image.fromarray((M.astype(np.uint8) * 255), mode="L")
        a = np.asarray(softened.filter(ImageFilter.GaussianBlur(radius=feather_px)), dtype=np.float32) / 255.0
        a = np.array(a, copy=True)
        a[M] = 1.0
        a[~(M | F)] = 0.0
    else:
        a = M.astype(np.float32)
    A = np.asarray(R, dtype=np.float32)
    calibration = None
    if calib_ring_px is not None and calib_max is None:
        raise ValueError("--calib-ring-px richiede --calib-max: il limite di calibrazione va dichiarato")
    if calib_ring_px is not None:
        B, calibration = tone_calibrate(R, C, M, F, calib_ring_px, calib_max, calib_mode, calib_spread_warn)
    elif calib_max is not None or calib_spread_warn is not None:
        raise ValueError("--calib-max e --calib-spread-warn richiedono --calib-ring-px")
    else:
        B = np.asarray(C, dtype=np.float32)
    pixels = np.rint(A * (1 - a[:, :, None]) + B * a[:, :, None]).astype(np.uint8)
    # Explicit exact restoration of every protected pixel.
    original = np.asarray(R)
    pixels[~(M | F)] = original[~(M | F)]
    result = Image.fromarray(pixels, mode="RGBA")
    # Preserve original color profile when present (the base reference is authoritative).
    with Image.open(ref) as original_file:
        icc = original_file.info.get("icc_profile")
    options = {"icc_profile": icc} if icc else {}
    result.save(out_path, format="PNG", **options)
    verdict = gate_edit(ref, out_path, mask, band)
    verdict.update({"original_sha256": sha256_file(ref), "result_sha256": sha256_file(out_path)})
    verdict["candidate_sha256"] = sha256_file(candidate)
    verdict["calibrazione_tonale"] = calibration if calibration else "NOT_APPLIED"
    if verdict["G4"] != "PASS" or verdict["G5"] != "PASS":
        out_path.unlink(missing_ok=True)
        verdict["result"] = "REJECTED"
    else:
        verdict["result"] = "G4_G5_PASS_G6_PENDING"
    return verdict


def diffmap(ref, other, out, mask=None, band=None):
    """Mappa visiva del diff: REF in grigio scuro, ogni pixel diverso in magenta pieno.

    Solo lettura su REF e OTHER; OUT deve essere un PNG nuovo. Con MASK (e BAND) conta
    anche i pixel cambiati fuori da M|F, cioè la stessa misura di G5.
    """
    out_path = Path(out)
    if out_path.suffix.lower() != ".png":
        raise ValueError("la mappa del diff deve essere PNG lossless")
    if out_path.resolve() in {Path(x).resolve() for x in (ref, other, mask, band) if x}:
        raise ValueError("la mappa non può sovrascrivere i file di ingresso")
    R, X = read_rgba(ref), read_rgba(other)
    if R.size != X.size:
        raise ValueError(f"dimensioni diverse: {R.size} != {X.size}; il confronto pixel richiede la stessa geometria")
    A, B = np.asarray(R), np.asarray(X)
    diff = np.any(A != B, axis=-1)
    grey = (np.asarray(R.convert("L"), dtype=np.float32) * 0.35).astype(np.uint8)
    img = np.stack([grey, grey, grey], axis=-1)
    img[diff] = (255, 0, 255)
    Image.fromarray(img, mode="RGB").save(out_path, format="PNG")
    record = {
        "pixel_totali": int(diff.size),
        "pixel_cambiati": int(np.count_nonzero(diff)),
        "percentuale_cambiata": round(100.0 * np.count_nonzero(diff) / diff.size, 3),
        "mappa": str(out_path),
        "mappa_sha256": sha256_file(out_path),
    }
    if mask:
        M, F = masks(mask, band, R.size)
        record["pixel_cambiati_fuori_da_M_F"] = int(np.count_nonzero(diff & ~(M | F)))
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="cmd", required=True)
    cp = sp.add_parser("copy")
    cp.add_argument("original")
    cp.add_argument("copia")
    ep = sp.add_parser("edit")
    ep.add_argument("ref")
    ep.add_argument("result")
    ep.add_argument("mask")
    ep.add_argument("band", nargs="?")
    dp = sp.add_parser("diffmap")
    dp.add_argument("ref")
    dp.add_argument("other")
    dp.add_argument("out")
    dp.add_argument("mask", nargs="?")
    dp.add_argument("band", nargs="?")
    co = sp.add_parser("compose")
    co.add_argument("ref")
    co.add_argument("candidate")
    co.add_argument("mask")
    co.add_argument("out")
    co.add_argument("--band")
    co.add_argument("--feather-px", type=float)
    co.add_argument("--calib-ring-px", type=float, help="larghezza anello K fuori da M|F per la calibrazione tonale")
    co.add_argument("--calib-max", type=float, help="scarto massimo ammesso (picco); oltre, il compose si ferma")
    co.add_argument("--calib-mode", choices=["field", "offset"], default="field",
                    help="field: scarto variabile raccordato al bordo (default); offset: uno scarto per canale")
    co.add_argument("--calib-spread-warn", type=float,
                    help="soglia di dispersione dei settori; obbligatoria con --calib-mode offset, oltre: T1 WARN")
    args = p.parse_args()
    try:
        if args.cmd == "copy":
            result = gate_copy(args.original, args.copia)
            ok = result["L1"] == "PASS" or result["L2"] == "WARN"
        elif args.cmd == "diffmap":
            result = diffmap(args.ref, args.other, args.out, args.mask, args.band)
            ok = True
        elif args.cmd == "edit":
            result = gate_edit(args.ref, args.result, args.mask, args.band)
            ok = result["G4"] == "PASS" and result["G5"] == "PASS"
        else:
            result = compose(args.ref, args.candidate, args.mask, args.out, args.band, args.feather_px,
                             args.calib_ring_px, args.calib_max, args.calib_mode, args.calib_spread_warn)
            ok = result.get("result") == "G4_G5_PASS_G6_PENDING"
    except (OSError, ValueError) as exc:
        result, ok = {"status": "FAIL", "error": str(exc)}, False
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
