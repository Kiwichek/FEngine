-- Default demo script for the headless runner. It is intentionally tiny:
-- it proves the Luau runtime ticks in lockstep with the physics step.

local elapsed = 0.0
local ticks = 0

function on_init()
    engine.log("headless demo script started")
end

function on_update(dt: number)
    ticks += 1
    elapsed += dt
    if ticks % 300 == 0 then
        engine.log(string.format("simulated %.1fs (%d ticks)", elapsed, ticks))
    end
end
