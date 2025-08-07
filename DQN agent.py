from stable_baselines3 import DQN
import gym

# Define custom environment
class CustomCartPole(gym.envs.classic_control.CartPoleEnv):
    def step(self, action):
        # Override the default step function
        state, reward, done, info = super().step(action)
        
        # Add custom reward logic
        reward += 1  # Reward the agent for each step it survives
        return state, reward, done, info

# Create and train the DQN agent
model = DQN("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)

# Evaluate the agent
obs = env.reset()
for _ in range(1000):
    action, _states = model.predict(obs)
    obs, reward, done, info = env.step(action)
    env.render()
    if done:
        obs = env.reset()

