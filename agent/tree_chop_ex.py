import cv2
import gym
import minerl

from minerl.herobraine.env_specs.treechop_specs import Treechop

# Register a custom Treechop environment with higher-resolution images.
spec = Treechop(
    name="MineRLTreechopCustom-v0",
    resolution=(640, 640),
)
spec.register()

env = gym.make("MineRLTreechopCustom-v0")

try:
    # Start an episode and receive the initial observation.
    obs = env.reset()

    print("Observation keys:", list(obs.keys()))
    print("Image shape:", obs["pov"].shape)
    print("Click the preview and press Q to stop.")

    done = False
    total_reward = 0.0
    step = 0

    while not done:
        # Begin with all controls inactive.
        action = env.action_space.noop()

        # Scripted behavior for testing, not a learned policy.
        action["attack"] = 1
        action["camera"] = [0, 2]  # Vertical, horizontal rotation.

        # Advance Minecraft by one step.
        obs, reward, done, info = env.step(action)

        total_reward += reward
        step += 1

        if reward != 0:
            print(
                f"Step {step}: reward={reward}, "
                f"total reward={total_reward}"
            )

        # Display the observation at its native 640 × 640 resolution.
        # MineRL supplies RGB; OpenCV expects BGR.
        frame = cv2.cvtColor(obs["pov"], cv2.COLOR_RGB2BGR)
        cv2.imshow("Treechop agent view - Q to quit", frame)

        # Process preview events and allow an early exit.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Stopped by user.")
            break

    print(f"Finished after {step} steps.")
    print(f"Total reward: {total_reward}")

finally:
    # Release resources even if an error occurs.
    try:
        env.close()
    finally:
        cv2.destroyAllWindows()