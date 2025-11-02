# Lunar Lander Reinforcement Learning

A reinforcement learning project that trains and evaluates multiple deep reinforcement learning algorithms on the Lunar Lander environment from Gymnasium. This project implements DQN (Deep Q-Network), A2C (Advantage Actor-Critic), and PPO (Proximal Policy Optimization) algorithms using Stable-Baselines3.

## 🚀 Features

- **Multiple RL Algorithms**: Implementation of DQN, A2C, and PPO algorithms
- **Early Stopping**: Automatic training termination when performance plateaus
- **Model Checkpointing**: Periodic saving of trained models during training
- **Interactive Training & Testing**: Command-line interface for easy model training and evaluation
- **Optimized Hyperparameters**: Pre-tuned hyperparameters for each algorithm

## 📋 Requirements

- Python 3.9+
- See `requirements.txt` for all dependencies

Main dependencies:
- `gymnasium==0.29.1`
- `stable-baselines3==2.2.1`
- `torch>=2.0.0`
- `numpy>=1.21.0`

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/lunarlander.git
cd lunarlander
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On Linux/Mac
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📖 Usage

### Training a Model

Run any of the algorithm scripts:

**DQN:**
```bash
python lunar_lander_dqn.py
```

**A2C:**
```bash
python lunar_lander_a2c.py
```

**PPO:**
```bash
python lunar_lander_ppo.py
```

When you run the script, you'll see an interactive menu:

1. **Train new model**: Train a new model with customizable parameters
   - Total timesteps (default: 100,000)
   - Early stopping patience (default: 5)
   - Minimum improvement threshold (default: 10.0)

2. **Test existing model**: Evaluate a previously trained model
   - Number of test episodes (default: 10)

3. **Exit**: Exit the program

### Example Training Session

```
=== Lunar Lander with DQN ===
1. Train new model
2. Test existing model
3. Exit

Your choice: 1
Enter total timesteps for training (default: 100000): 100000
Enter early stopping patience (default: 5): 5
Enter minimum improvement threshold (default: 10.0): 10.0
Starting training...
```

### Model Files

Trained models are automatically saved in:
- DQN models: `trained_models/dqn/`
- A2C models: `trained_models/a2c/`
- PPO models: `trained_models/ppo/`

Models are saved periodically during training (every 10,000 timesteps by default).

## 🏗️ Project Structure

```
lunarlander/
├── lunar_lander_dqn.py      # DQN implementation
├── lunar_lander_a2c.py      # A2C implementation
├── lunar_lander_ppo.py      # PPO implementation
├── A2C_SAC_PPO.py           # Combined algorithms script
├── requirements.txt         # Python dependencies
├── trained_models/          # Saved model checkpoints
│   ├── dqn/
│   ├── a2c/
│   └── ppo/
└── logs/                    # Training logs for TensorBoard
```

## 🎯 Algorithms

### DQN (Deep Q-Network)
- Off-policy algorithm
- Uses experience replay
- Optimized hyperparameters: learning rate=1e-4, gamma=0.99

### A2C (Advantage Actor-Critic)
- On-policy algorithm
- Uses advantage estimation
- Optimized hyperparameters: learning rate=7e-4, n_steps=5

### PPO (Proximal Policy Optimization)
- On-policy algorithm
- Uses clipped surrogate objective
- Optimized hyperparameters: learning rate=1e-4, n_steps=1024

## 📊 Training Features

All implementations include:

- **Periodic Checkpointing**: Models are saved at regular intervals
- **Early Stopping**: Training stops automatically if no improvement is detected
- **Performance Evaluation**: Automatic evaluation during training
- **Best Model Tracking**: The best performing model is automatically tracked and loaded

## 🔍 Environment

The project uses the **LunarLander-v2** environment from Gymnasium, where the agent learns to land a spacecraft on the moon's surface using:
- Main engine (thrust up/down)
- Lateral engines (thrust left/right)
- No action

## 📝 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Contributions are welcome! Feel free to submit issues or pull requests.

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

