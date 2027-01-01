-- FEngine RL demo: drive the "Car" cube with actions from a neural network.
--
-- The Python bridge (or your own RL loop) calls:
--   on_reset()             at the start of every episode
--   apply_action(actions)  with { throttle, steer, jump } from the network
--
-- This script reports progress with add_reward(value) / finish_episode(done).

local EPISODE_STEPS = 300

local steps = 0

function on_reset()
    steps = 0
    -- Domain randomization: move the obstacle block to a random lane.
    engine.set_translation("Obstacle", math.random(-4, 4), 0.5, math.random(-6, -2))
end

function apply_action(actions)
    local throttle = actions[1] or 0
    local steer = actions[2] or 0
    -- Simple kinematic car: throttle pushes along X, steering slides along Z.
    engine.set_velocity("Car", throttle * 4.0, 0.0, steer * 4.0)
    if (actions[3] or 0) > 0.5 then
        add_reward(0.05)
    end
end

function on_update(dt)
    steps += 1
    -- Survival reward: staying alive (not finished) pays a small bonus.
    add_reward(0.01)
    if steps >= EPISODE_STEPS then
        finish_episode(true)
    end
end
