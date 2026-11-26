-- FEngine Sandbox Luau Script
local elapsed = 0.0
local next_ping = 1.0

function on_init()
    engine.log("Hello from Luau! Engine v" .. engine.version)
end

function on_update(dt: number)
    elapsed += dt
    if elapsed >= next_ping then
        engine.log(string.format("Luau heartbeat: %.1fs", elapsed))
        next_ping += 2.0
    end
end
