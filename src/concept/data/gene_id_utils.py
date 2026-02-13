"""Gene ID utilities: symbol → Ensembl mapping for tokenizer alignment."""

from __future__ import annotations

import os
import pickle
from typing import Optional

from anndata import AnnData


def symbols_to_ensembl(
    symbols: list[str],
    species: str = "human",
    cache_path: Optional[str] = None,
) -> dict[str, str]:
    """Map gene symbols to Ensembl IDs via mygene. Uses cache if cache_path exists."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    try:
        import mygene
    except ImportError:
        raise ImportError("mygene required for symbol→Ensembl mapping: pip install mygene")
    mg = mygene.MyGeneInfo()
    out = {}
    for i in range(0, len(symbols), 1000):
        batch = symbols[i : i + 1000]
        try:
            for r in mg.querymany(batch, scopes="symbol,alias", fields="ensembl.gene", species=species, returnall=False, as_dataframe=False):
                q = r.get("query", "")
                e = r.get("ensembl", {}) or {}
                eid = (e[0].get("gene", "") if isinstance(e, list) and e else e.get("gene", "")) if e else ""
                out[q] = eid or q
        except Exception:
            for s in batch:
                out.setdefault(s, s)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(out, f)
    return out


def ensure_ensembl_var(
    adata: AnnData,
    var_column: str = "_index",
    symbol_column: str = "_index",
    species: str = "human",
    cache_dir: Optional[str] = None,
) -> tuple[AnnData, str]:
    """
    Ensure adata has a var column with Ensembl IDs. If existing column looks like Ensembl, return it.
    Else map symbols via mygene and add column; return (adata, column_name).
    """
    symbols = adata.var_names.tolist() if symbol_column == "_index" else adata.var[symbol_column].tolist()
    sample = symbols[:20]
    if any(str(s).startswith(("ENSG", "ENSMUSG")) for s in sample if s):
        return adata, var_column
    for col in ("gene_id", "feature_id"):
        if col in adata.var.columns and any(str(v).startswith(("ENSG", "ENSMUSG")) for v in adata.var[col].values[:20]):
            return adata, col
    cache_path = os.path.join(cache_dir, f"symbol_to_ensembl_{species}_{len(symbols)}.pkl") if cache_dir else None
    sym2e = symbols_to_ensembl(symbols, species=species, cache_path=cache_path)
    ensembl = [sym2e.get(s, "") for s in symbols]
    col_name = "ensembl_id" if var_column == "_index" else var_column
    adata.var[col_name] = ensembl
    return adata, col_name


def load_paths_and_ensure_ensembl(
    paths: list[str],
    var_column: str = "_index",
    species: str = "human",
    cache_dir: Optional[str] = None,
    filter_gex: bool = True,
) -> tuple[list[AnnData], str]:
    """
    Load h5ad paths, optionally filter to GEX, ensure Ensembl var column.
    Returns (adata_list, var_column_to_use) for building InMemoryCollection.
    """
    import scanpy as sc

    adata_list = []
    resolved_var = var_column
    for path in paths:
        adata = sc.read_h5ad(path)
        if filter_gex and "feature_types" in adata.var.columns:
            adata = adata[:, adata.var["feature_types"] == "GEX"].copy()
        cache_d = (os.path.join(os.path.dirname(path), ".gene_mapping_cache") if cache_dir is None else cache_dir)
        adata, resolved_var = ensure_ensembl_var(adata, var_column=var_column, symbol_column="_index", species=species, cache_dir=cache_d)
        adata_list.append(adata)
    return adata_list, resolved_var
