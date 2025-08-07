import gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

# Create the custom environment
env = CustomCartPole()

# Create the environment
env = gym.make("CartPole-v1")
env.reset()  # Reset the environment to start
# env.render()  # Render the environment (visualize the simulation)

# Create and configure the agent (PPO)
model = PPO("MlpPolicy", env, verbose=1)

# Train the agent
model.learn(total_timesteps=10000)

# Test the trained agent
obs = env.reset()
for _ in range(1000):  # Run for 1000 timesteps
    action, _states = model.predict(obs)
    obs, reward, done, info = env.step(action)
    env.render()  # Render the environment to visualize the agent
    if done:
        obs = env.reset()

class TensorBoardCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TensorBoardCallback, self).__init__(verbose)
    def _on_step(self):
        return True

model.learn(total_timesteps=10000, callback=TensorBoardCallback())

# Save the trained model
model.save("ppo_cartpole_model")

# Load the model
loaded_model = PPO.load("ppo_cartpole_model")