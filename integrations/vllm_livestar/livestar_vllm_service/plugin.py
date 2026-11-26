from fastapi import FastAPI, HTTPException, Request
from starlette.responses import JSONResponse

from . import PLUGIN_NAME
from .protocol import BeamSearchRequest, CacheClearRequest, GenerateRequest, GatedGenerateRequest
from .serving import LiveStarServing


class LiveStarEndpointPlugin:
    name = PLUGIN_NAME
    required_tasks = ("generate",)

    def attach_router(self, app: FastAPI) -> None:
        @app.get("/v1/livestar/info")
        async def info(raw_request: Request):
            handler = getattr(raw_request.app.state, "livestar", None)
            if handler is None:
                raise HTTPException(status_code=503, detail="LiveStar plugin is not initialized")
            return handler.info()

        @app.post("/v1/livestar/generate")
        async def generate(body: GenerateRequest, raw_request: Request):
            # The serving layer already produces JSON-native values.
            return JSONResponse(await _handler(raw_request).generate(body, raw_request))

        @app.post("/v1/livestar/beam_search")
        async def beam_search(body: BeamSearchRequest, raw_request: Request):
            return await _handler(raw_request).beam_search(body, raw_request)

        @app.post("/v1/livestar/gated_generate")
        async def gated_generate(body: GatedGenerateRequest, raw_request: Request):
            return JSONResponse(await _handler(raw_request).gated_generate(body, raw_request))

        @app.post("/v1/livestar/cache/clear")
        async def cache_clear(body: CacheClearRequest, raw_request: Request):
            return await _handler(raw_request).clear_cache(body)

    async def init_state(self, engine_client, state, args) -> None:
        if engine_client is None:
            state.livestar = None
            return
        state.livestar = await LiveStarServing.create(engine_client, state, args)


def _handler(raw_request: Request) -> LiveStarServing:
    handler = getattr(raw_request.app.state, "livestar", None)
    if handler is None:
        raise HTTPException(status_code=503, detail="LiveStar plugin is not initialized")
    return handler
