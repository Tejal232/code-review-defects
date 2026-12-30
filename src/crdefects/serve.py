"""FastAPI surface: health check and diff-review endpoint over a repo index."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException

from crdefects import __version__
from crdefects.config import Settings
from crdefects.pipeline import (
    DefectProposal,
    ReviewRequest,
    build_index_from_dir,
    review_diff,
)


def create_app(index_root: str | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="crdefects", version=__version__, docs_url="/docs")

    if index_root is not None:
        retriever, chunks_by_path = build_index_from_dir(index_root)
    else:
        retriever, chunks_by_path = None, None

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "indexed_chunks": len(retriever.chunks) if retriever is not None else 0,
            "model": "retrieval-bm25" if retriever is not None else "none",
            "fp_budget_per_pr": settings.fp_budget_per_pr,
            "top_k_files": settings.top_k_files,
            "holdout_cutoff": settings.holdout_cutoff,
        }

    @app.post("/review", response_model=list[DefectProposal])
    def review(request: ReviewRequest) -> list[DefectProposal]:
        if retriever is None or chunks_by_path is None:
            raise HTTPException(status_code=503, detail="no index built; mount data and set CRD_INDEX_DIR")
        if not request.diff.strip():
            raise HTTPException(status_code=422, detail="empty diff")
        return review_diff(
            request,
            retriever,
            chunks_by_path,
            fp_budget_per_pr=settings.fp_budget_per_pr,
            top_k_files=settings.top_k_files,
        )

    return app


# Module-level app for `uvicorn crdefects.serve:app` (compose entrypoint).
app = create_app(index_root=os.environ.get("CRD_INDEX_DIR") or None)
