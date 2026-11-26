"""Official fine-control screenshot/action ordering without a fixed loop gap."""


async def gameworld_loop(supervisor, client, episode):
    while supervisor.valid(episode):
        await supervisor.act(client, episode, "native_step")
