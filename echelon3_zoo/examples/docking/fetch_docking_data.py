"""Скачивает РЕАЛЬНЫЕ докинг-датасеты в раскладке, которую читает
``echelon3_zoo.docking.DockingComplexDataset`` (директория на комплекс: белок .pdb +
лиганд .sdf/.mol2).

PoseBusters Benchmark — публичный (Zenodo), скачивается напрямую. PDBBind требует
регистрации на pdbbind.org.cn (скачивается вручную), после чего кладётся тем же
DockingComplexDataset (`ligand_file: "{name}_ligand.mol2"`).
"""
import argparse
import os
import tarfile
import urllib.request

SOURCES = {
    # PoseBusters Benchmark set: target_X/{target_X_protein.pdb, target_X_ligand.sdf}
    "posebusters": {
        "url": "https://zenodo.org/records/19138652/files/posebusters_benchmark_set.tar.gz",
        "size": "~1.9 GB",
        "note": "PoseBusters Benchmark (308/428 complexes), public. Layout: "
                "<name>/<name>_protein.pdb + <name>_ligand.sdf",
    },
}

PDBBIND_NOTE = (
    "PDBBind requires (free) registration at http://www.pdbbind.org.cn — download the\n"
    "refined/general set manually, extract, and point data.*.config.root at it with\n"
    "protein_file: '{name}_protein.pdb', ligand_file: '{name}_ligand.mol2'."
)


def _download(url, dst):
    def _hook(block, bsize, total):
        if total > 0:
            pct = min(100, block * bsize * 100 // total)
            print(f"\r  downloading… {pct}%", end="", flush=True)
    urllib.request.urlretrieve(url, dst, _hook)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(SOURCES) + ["pdbbind"], default="posebusters")
    ap.add_argument("--root", default="./real_docking_data")
    args = ap.parse_args()

    if args.dataset == "pdbbind":
        print(PDBBIND_NOTE)
        return

    src = SOURCES[args.dataset]
    os.makedirs(args.root, exist_ok=True)
    tar_path = os.path.join(args.root, os.path.basename(src["url"]))
    print(f"--> {args.dataset}: {src['note']}\n--> size {src['size']}, url {src['url']}")
    if not os.path.exists(tar_path):
        _download(src["url"], tar_path)
    print("--> extracting…")
    with tarfile.open(tar_path) as t:
        t.extractall(args.root)
    print(f"--> done. Point data.*.config.root at a split under {args.root} "
          f"(protein_file/ligand_file support the {{name}} placeholder).")


if __name__ == "__main__":
    main()
