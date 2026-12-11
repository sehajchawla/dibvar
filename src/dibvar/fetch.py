"""Resumable, parallel downloader for Gaia DR4 epoch RVS spectra (DataLink EPOCH_SPECTRUM_RVS).

Usage:
    python -m dibvar.fetch samples/gonogo_all.csv data/raw --chunk 8 --workers 4

Each chunk of source_ids is written to <outdir>/chunk_<hash>.csv. A chunk is skipped if a valid file
(header starting with 'solution_id' and every requested source_id present) already exists, so the
command can be re-run after interruptions. Progress and failures are appended to <outdir>/fetch.log.
"""
import argparse, hashlib, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.parse, urllib.request
import numpy as np
import pandas as pd

URL = "https://gea.esac.esa.int/data-server/data"
LOCK = threading.Lock()


def log(outdir, msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    with LOCK:
        with open(os.path.join(outdir, "fetch.log"), "a") as f:
            f.write(line + "\n")
        print(line, flush=True)


def chunk_path(outdir, ids):
    h = hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()[:12]
    return os.path.join(outdir, f"chunk_{h}.csv")


def valid(path, ids):
    if not os.path.exists(path) or os.path.getsize(path) < 100:
        return False
    with open(path) as f:
        if not f.readline().startswith("solution_id"):
            return False
    got = set(pd.read_csv(path, usecols=["source_id"]).source_id.unique())
    return set(ids) <= got


def fetch_chunk(ids, outdir, tries=5, timeout=1800):
    path = chunk_path(outdir, ids)
    if valid(path, ids):
        return path, "cached"
    data = urllib.parse.urlencode({
        "RETRIEVAL_TYPE": "EPOCH_SPECTRUM_RVS", "ID": ",".join(map(str, ids)), "RELEASE": "Gaia DR4",
        "FORMAT": "csv", "DATA_STRUCTURE": "DATAMODEL_GAIA", "VALID_DATA": "false"}).encode()
    for k in range(tries):
        t0 = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, data=data), timeout=timeout) as r:
                body = r.read()
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(body)
            if valid(tmp, ids):
                os.replace(tmp, path)
                return path, f"ok {len(body)/1e6:.1f}MB {time.time()-t0:.0f}s"
            # partial: some ids missing (e.g. no epoch spectra) -> keep if non-empty after last try
            missing = set(ids) - set(pd.read_csv(tmp, usecols=["source_id"]).source_id.unique()) \
                if open(tmp).readline().startswith("solution_id") else set(ids)
            if k == tries - 1 and len(missing) < len(ids):
                os.replace(tmp, path)
                return path, f"partial missing={sorted(missing)}"
            err = f"invalid response (missing {len(missing)})"
        except Exception as e:  # network / HTTP errors
            err = repr(e)[:200]
        wait = min(30 * 2 ** k, 600)
        log(outdir, f"retry {k+1}/{tries} chunk {os.path.basename(path)}: {err}; sleeping {wait}s")
        time.sleep(wait)
    return path, "FAILED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample"); ap.add_argument("outdir")
    ap.add_argument("--chunk", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    smp = pd.read_csv(a.sample)
    if "pair" in smp.columns:  # interleave matched pairs so a partial download stays balanced
        smp = smp.sort_values(["pair", "grp"])
    elif "w" in smp.columns:   # highest-information stars first; controls interleaved
        smp = smp.assign(_o=np.where(smp.grp == "control", smp.groupby("grp").cumcount() * 2 + 1,
                                     smp.groupby("grp").cumcount() * 2)).sort_values("_o")
    ids = list(dict.fromkeys(smp.source_id.astype("int64").tolist()))
    have = set()
    for f in os.listdir(a.outdir):   # skip sources already present in any finished chunk file
        if f.startswith("chunk_") and f.endswith(".csv"):
            try:
                have |= set(pd.read_csv(os.path.join(a.outdir, f), usecols=["source_id"]).source_id.unique())
            except Exception:
                pass
    ids = [i for i in ids if i not in have]
    chunks = [ids[i:i + a.chunk] for i in range(0, len(ids), a.chunk)]
    log(a.outdir, f"start: {len(ids)} sources in {len(chunks)} chunks, {a.workers} workers")
    done = failed = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch_chunk, c, a.outdir): c for c in chunks}
        for f in as_completed(futs):
            path, status = f.result()
            done += 1; failed += status == "FAILED"
            log(a.outdir, f"[{done}/{len(chunks)}] {os.path.basename(path)} {status}")
    log(a.outdir, f"finished: {done - failed} ok, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
