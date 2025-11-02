import gymnasium as gym
from stable_baselines3 import DQN
import numpy as np
import os
from datetime import datetime

class LunarLanderTrainer:
    def __init__(self, env_name="LunarLander-v2"):
        self.env = gym.make(env_name)
        
        # Initialize DQN model with optimized hyperparameters
        self.model = DQN(
            "MlpPolicy",
            self.env,
            learning_rate=1e-4,
            buffer_size=100000,
            learning_starts=1000,
            batch_size=128,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=250,
            exploration_fraction=0.12,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            max_grad_norm=10,
            verbose=1
        )
        
        # Create directories for model saving
        self.models_dir = "trained_models/dqn"
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Early stopping parameters
        self.best_mean_reward = -np.inf
        self.no_improvement_count = 0

    def train(self, total_timesteps=100000, save_interval=10000, patience=5, min_improvement=10.0):
        """Train the DQN model with periodic saving and early stopping
        
        Args:
            total_timesteps (int): Maximum number of timesteps to train for
            save_interval (int): How often to save and evaluate the model
            patience (int): Number of evaluations without improvement before early stopping
            min_improvement (float): Minimum improvement in mean reward to reset patience counter
        """
        print("Starting training...")
        print(f"Early stopping patience: {patience} evaluations")
        print(f"Minimum improvement threshold: {min_improvement}")
        
        timesteps_elapsed = 0
        best_model_path = None
        
        while timesteps_elapsed < total_timesteps:
            # Train for save_interval timesteps
            current_steps = min(save_interval, total_timesteps - timesteps_elapsed)
            self.model.learn(total_timesteps=current_steps)
            timesteps_elapsed += current_steps
            
            # Save model checkpoint
            save_path = os.path.join(self.models_dir, f"dqn_lunar_{timesteps_elapsed}")
            self.model.save(save_path)
            
            # Evaluate current performance
            mean_reward = self.evaluate(episodes=5)
            print(f"Timesteps: {timesteps_elapsed}/{total_timesteps}")
            print(f"Mean Reward: {mean_reward:.2f}")
            
            # Early stopping check
            if mean_reward > self.best_mean_reward + min_improvement:
                print(f"Mean reward improved from {self.best_mean_reward:.2f} to {mean_reward:.2f}")
                self.best_mean_reward = mean_reward
                self.no_improvement_count = 0
                best_model_path = save_path
            else:
                self.no_improvement_count += 1
                print(f"No significant improvement for {self.no_improvement_count} evaluations")
                
                if self.no_improvement_count >= patience:
                    print("\nEarly stopping triggered!")
                    print(f"No significant improvement for {patience} consecutive evaluations")
                    if best_model_path and os.path.exists(best_model_path + ".zip"):
                        print(f"Loading best model from: {best_model_path}")
                        self.model = DQN.load(best_model_path, env=self.env)
                    break

    def evaluate(self, episodes=10):
        """Evaluate the model's performance"""
        rewards = []
        
        for episode in range(episodes):
            obs, _ = self.env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action, _ = self.model.predict(obs)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                episode_reward += reward
                done = terminated or truncated
            
            rewards.append(episode_reward)
            print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}")
        
        return np.mean(rewards)

    def __del__(self):
        """Clean up resources"""
        self.env.close()

def main():
    # Create and train the agent
    trainer = LunarLanderTrainer()
    
    print("=== Lunar Lander with DQN ===")
    print("1. Train new model")
    print("2. Test existing model")
    print("3. Exit")
    
    while True:
        choice = input("\nYour choice: ")
        
        if choice == "1":
            timesteps = int(input("Enter total timesteps for training (default: 100000): ") or "100000")
            patience = int(input("Enter early stopping patience (default: 5): ") or "5")
            min_improvement = float(input("Enter minimum improvement threshold (default: 10.0): ") or "10.0")
            trainer.train(total_timesteps=timesteps, patience=patience, min_improvement=min_improvement)
            
        elif choice == "2":
            if os.path.exists(trainer.models_dir):
                # Load the latest model
                model_files = [f for f in os.listdir(trainer.models_dir) if f.startswith("dqn_lunar")]
                if model_files:
                    # Extract timestep number from filename, removing .zip extension
                    latest_model = max(model_files, key=lambda x: int(x.split("_")[-1].replace(".zip", "")))
                    model_path = os.path.join(trainer.models_dir, latest_model)
                    trainer.model = DQN.load(model_path, env=trainer.env)
                    print(f"Loaded model: {latest_model}")
                    
                    episodes = int(input("Enter number of test episodes (default: 10): ") or "10")
                    mean_reward = trainer.evaluate(episodes=episodes)
                    print(f"\nAverage Reward over {episodes} episodes: {mean_reward:.2f}")
                else:
                    print("No trained models found. Please train a model first.")
            else:
                print("No trained models found. Please train a model first.")
            
        elif choice == "3":
            print("Exiting program...")
            break
            
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main() 