from __future__ import annotations

from typing import Any, Callable

from fastapi import APIRouter, Body, HTTPException, Query

from modules.danbooru_tag_help import DanbooruTagHelpStore

_default_store: DanbooruTagHelpStore | None = None


def get_default_store() -> DanbooruTagHelpStore:
    global _default_store
    if _default_store is None:
        import modules.config
        _default_store = DanbooruTagHelpStore(modules.config.path_tag_data)
    return _default_store


def _default_model_context(base_model: str | None = None) -> dict:
    import modules.config
    return modules.config.get_tag_help_model_context(base_model)


def create_tag_help_router(store: DanbooruTagHelpStore | None = None,
                           model_context_fn: Callable[[str | None], dict] | None = None) -> APIRouter:
    router = APIRouter(prefix='/api/tags', tags=['tag-help'])

    def _store() -> DanbooruTagHelpStore:
        return store if store is not None else get_default_store()

    def _model(base_model: str | None) -> dict:
        fn = model_context_fn or _default_model_context
        try:
            return fn(base_model or None)
        except Exception as exc:  # noqa: BLE001 - fail closed, tell the UI why
            return {'base_model': base_model or '', 'architecture': None, 'sub_architecture': None,
                    'supported': False, 'source': 'error', 'error': str(exc)}

    @router.get('/status')
    def tag_status(base_model: str | None = Query(default=None)) -> dict[str, Any]:
        return {'model': _model(base_model), 'index': _store().status()}

    @router.post('/download')
    def tag_download(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        force = bool((payload or {}).get('force', False))
        outcome = _store().start_download_and_build(force=force)
        return {'status': outcome, 'index': _store().status()}

    @router.get('/autocomplete')
    def tag_autocomplete(q: str = Query(default=''), base_model: str | None = Query(default=None),
                         limit: int = Query(default=25, ge=1, le=60)) -> dict[str, Any]:
        s = _store()
        model = _model(base_model)
        ready = s.is_ready()
        if not model.get('supported'):
            return {'supported': False, 'ready': ready, 'items': []}
        return {'supported': True, 'ready': ready, 'items': s.autocomplete(q, limit) if ready else []}

    @router.get('/related')
    def tag_related(q: str = Query(default=''), anchor: str | None = Query(default=None),
                    limit: int = Query(default=30, ge=1, le=80)) -> dict[str, Any]:
        s = _store()
        if not s.is_ready():
            return {'ready': False, 'query': q}
        payload = s.search_related(q, anchor_tag=anchor, limit=limit)
        payload['ready'] = True
        return payload

    @router.get('/detail')
    def tag_detail(tag: str = Query(...)) -> dict[str, Any]:
        s = _store()
        if not s.is_ready():
            return {'ready': False, 'detail': None}
        detail = s.get_tag_detail(tag)
        if detail is None:
            raise HTTPException(status_code=404, detail='Unknown tag')
        return {'ready': True, 'detail': detail}

    @router.get('/groups')
    def tag_groups(q: str | None = Query(default=None)) -> dict[str, Any]:
        s = _store()
        if not s.is_ready():
            return {'ready': False, 'groups': []}
        return {'ready': True, 'groups': s.list_tag_groups(q)}

    @router.get('/group')
    def tag_group(title: str = Query(...)) -> dict[str, Any]:
        s = _store()
        if not s.is_ready():
            return {'ready': False, 'group': None}
        group = s.get_tag_group(title)
        if group is None:
            raise HTTPException(status_code=404, detail='Unknown tag group')
        return {'ready': True, 'group': group}

    return router


tag_help_router = create_tag_help_router()
