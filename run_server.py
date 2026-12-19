import asyncio
import selectors

import uvicorn


def selector_loop_factory():
    return asyncio.SelectorEventLoop(selectors.SelectSelector())


if __name__ == "__main__":
    config = uvicorn.Config(
        "nl2sql.api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )

    server = uvicorn.Server(config)

    with asyncio.Runner(loop_factory=selector_loop_factory) as runner:
        runner.run(server.serve())