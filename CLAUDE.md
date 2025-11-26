# CLAUDE.md - AI Assistant Guide for Twin-TD3

## Project Overview

This repository implements **Twin-TD3 (TTD3)**, a deep reinforcement learning algorithm for optimizing **Secrecy Energy-Efficient UAV Communication** with **Reconfigurable Intelligent Surfaces (RIS)**.

**Research Paper**: IEEE WCNC 2023 - "Deep Reinforcement Learning for Secrecy Energy-Efficient UAV Communication with Reconfigurable Intelligent Surface"

### Problem Domain
- **Physical layer security (PLS)** in RIS-aided millimeter-wave UAV communications
- Presence of multiple eavesdroppers with imperfect channel state information (CSI)
- Goal: Maximize worst-case **Secrecy Energy Efficiency (SEE)** via joint optimization of:
  1. UAV flight trajectory
  2. UAV active beamforming
  3. RIS passive beamforming

### Key Innovation
Uses a **Twin DRL framework** with two agents:
- **Agent 1 (G_and_Phi)**: Optimizes UAV active beamforming (G) and RIS passive beamforming (Phi)
- **Agent 2 (UAV)**: Optimizes UAV flight trajectory

## Codebase Structure

```
Twin-TD3/
├── main_train.py          # Main training script with CLI arguments
├── run_simulation.py      # Run inference with trained models
├── load_and_plot.py       # Plot training results and metrics
│
├── td3.py                 # TD3 Agent implementation (recommended)
├── ddpg.py                # DDPG Agent implementation (baseline)
│
├── env.py                 # MiniSystem environment (main environment)
├── env1.py                # Alternative environment variant
├── entity.py              # Entity classes (UAV, RIS, User, Attacker)
├── channel.py             # mmWave channel modeling
├── math_tool.py           # Mathematical utility functions
├── render.py              # 3D visualization/rendering
├── data_manager.py        # Data storage and loading utilities
│
├── plot_ssr.py            # Plot Sum Secrecy Rate benchmarks
├── plot_see.py            # Plot Secrecy Energy Efficiency benchmarks
├── plot_traj.py           # Plot UAV trajectory benchmarks
│
├── batch_train.sh         # Batch training script
├── batch_eval.sh          # Batch evaluation script
│
├── data/
│   ├── init_location.xlsx # Initial positions (UAV, RIS, users, attackers)
│   └── storage/
│       └── benchmark/     # Pretrained model checkpoints
│
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Key Components

### 1. DRL Agents (`td3.py`, `ddpg.py`)

Both files implement:
- **Agent**: Main agent class with `choose_action()`, `remember()`, `learn()`, `save_models()`, `load_models()`
- **ActorNetwork**: Policy network (4 fully-connected layers with LayerNorm)
- **CriticNetwork**: Value network (4 FC layers + action value branch)
- **ReplayBuffer**: Experience replay memory
- **Noise**: OUActionNoise (Ornstein-Uhlenbeck) or AWGNActionNoise (Gaussian)

**TD3 vs DDPG differences**:
- TD3 uses twin critics (`critic_1`, `critic_2`) to reduce overestimation
- TD3 has delayed policy updates (`update_actor_interval=2`)
- TD3 takes minimum of two Q-values for target computation

### 2. Environment (`env.py`)

**MiniSystem class** - Main simulation environment:
- **Entities**: 1 UAV, 1 RIS, multiple users, 1+ attackers
- **State space**: Comprehensive channel matrices + UAV position
- **Action space**: UAV movement (2D) + beamforming matrix + RIS phase shifts
- **Reward designs**:
  - `'ssr'`: Sum Secrecy Rate (SSR)
  - `'see'`: Secrecy Energy Efficiency (with energy penalty)

Key methods:
- `reset()`: Reset environment to initial state
- `step()`: Execute action, return (new_state, reward, done, info)
- `observe()`: Get current state observation
- `reward()`: Calculate reward based on secure capacity

### 3. Entities (`entity.py`)

- **UAV**: Rotary-wing UAV with ULA antennas, beamforming matrix G
- **RIS**: Reconfigurable Intelligent Surface with UPA elements, phase shift matrix Phi
- **User**: Communication target with single antenna
- **Attacker**: Eavesdropper with single antenna

### 4. Channel Model (`channel.py`)

**mmWave_channel class**:
- Models millimeter-wave channels (28 GHz)
- Supports ULA, UPA, and single antenna configurations
- Implements path loss with shadow fading
- Computes array response vectors

## Development Workflows

### Training

```bash
# Basic training with TD3 and SEE optimization
python3 main_train.py --drl td3 --reward see

# Training with DDPG baseline
python3 main_train.py --drl ddpg --reward ssr

# Use pretrained UAV trajectory agent (recommended for stability)
python3 main_train.py --drl td3 --reward see --trained-uav

# Set episode count (default: 300)
python3 main_train.py --drl td3 --reward see --ep-num 300

# Set random seeds for reproducibility
python3 main_train.py --drl td3 --reward see --seeds 0 1
```

### Simulation/Inference

```bash
# Run simulation with trained models
python3 run_simulation.py --path data/storage/trained_uav/<DIR>
python3 run_simulation.py --path data/storage/scratch/<DIR>
```

### Plotting Results

```bash
# Plot all metrics for training results
python3 load_and_plot.py --path data/storage/trained_uav/<DIR> --ep-num 300

# Plot specific benchmarks (requires manual path edits in files)
python3 plot_ssr.py
python3 plot_see.py
python3 plot_traj.py
```

### Batch Operations

```bash
# Train all algorithm variants (5 runs each)
bash batch_train.sh

# Evaluate all trained models
bash batch_eval.sh
```

## Code Conventions

### Naming Conventions
- **Agent parameters**: `agent_X_param_dic` dictionaries
- **DRL algorithms**: `'td3'` or `'ddpg'`
- **Reward types**: `'ssr'` (Sum Secrecy Rate) or `'see'` (Secrecy Energy Efficiency)
- **Model files**: `Actor_<name>_TD3`, `Critic_<name>_TD3` (or `_ddpg`)

### Key Parameters

**Agent 1 (G_and_Phi)**:
- `alpha=0.0001` (actor learning rate)
- `beta=0.001` (critic learning rate)
- `tau=0.001` (soft update rate)
- `batch_size=64`
- Network: 800-600-512-256 neurons

**Agent 2 (UAV)**:
- Same learning rates
- Network: 400-300-256-128 neurons
- `action_noise_factor=0.5`

**Environment**:
- `step_num=100` (steps per episode)
- `episode_num=300` (training episodes)
- `user_num=2`, `attacker_num=1`
- `RIS_ant_num=4`, `UAV_ant_num=4`

### Data Storage Structure

Training results are saved to:
```
data/storage/
├── scratch/           # From-scratch training
│   └── td3_see/       # Format: <algo>_<reward>
└── trained_uav/       # Using pretrained UAV agent
    └── td3_see/
```

Each run directory contains:
- `Actor_*.pth`, `Critic_*.pth` - Model checkpoints
- `simulation_result_ep_X.mat` - Per-episode results
- `meta_data.mat` - Configuration metadata
- `step_num_per_episode.csv` - Episode lengths

## Key Algorithms

### Energy Consumption Model

Based on rotary-wing UAV propulsion (from IEEE LWC 2019):
```python
# In env.py
energy = delta_time * (P_0 + 3*P_0*v^2/U2_tip + 0.5*d_0*p*s*A*v^3 + P_i*sqrt(...))
```

### Reward Calculation

```python
# SSR reward: Sum of secure capacities across users
reward = sum(user.capacity - max(attacker.capacity) for user in users)

# SEE reward: SSR with energy penalty
reward += -0.1 * abs(reward) * normalized_energy
```

### Channel Capacity

Uses Shannon capacity with interference:
```python
alpha_k = |h_comprehensive * G_k|^2
beta_k = ||h_comprehensive * G_other||^2 + noise_power
capacity = log10(1 + alpha_k/beta_k)
```

## Common Tasks for AI Assistants

### 1. Modifying Hyperparameters
Edit in `main_train.py` lines 69-97:
- Learning rates: `alpha`, `beta`
- Network architecture: `layer1_size` through `layer4_size`
- Replay buffer: `memory_max_size`

### 2. Changing Environment Configuration
Edit in `main_train.py` lines 47-60 or modify `env.py`:
- `user_num`, `RIS_ant_num`, `UAV_ant_num`
- `reward_design` ('ssr' or 'see')
- `step_num` (steps per episode)

### 3. Adding New Reward Functions
Modify `env.py`:
- Add to `reward_design` options in `__init__()` (line 66)
- Implement logic in `step()` method (lines 242-250)
- Update `reward()` method if needed (lines 265-285)

### 4. Modifying Channel Model
Edit `channel.py`:
- Path loss exponents: `self.n` values in `init_type()`
- Shadow fading: `self.sigma` values
- Array response: `generate_array_response()` method

### 5. Analyzing Results
Use `load_and_plot.py`:
- Metrics plotted: reward, SSR, SEE, capacity, trajectory
- Output saved to `<path>/plot/` directory

## Dependencies

```
torch>=1.7.0
torchvision==0.13.0
numpy
scipy
matplotlib
pandas
openpyxl
seaborn
scikit-learn
```

## Important Notes

1. **GPU Support**: Automatically uses CUDA if available, falls back to CPU
2. **Random Seed**: Set with `--seeds` flag; affects only weight initialization
3. **Model Saving**: Checkpoints saved every 10 episodes + at training end
4. **Pretrained Models**: Located in `data/storage/benchmark/`
5. **Visualization**: Rendering disabled by default for speed (see `render_obj.render()` calls)

## Performance Benchmarks

| Algorithm | SSR (bits/s/Hz) | Energy (kJ) | SEE (bits/s/Hz/kJ) |
|-----------|-----------------|-------------|---------------------|
| TDDRL     | 5.03            | 12.4        | 40.8               |
| TTD3      | 6.05            | 12.7        | 48.2               |
| TDDRL+EC  | 4.68            | 11.2        | 39.4               |
| TTD3+EC   | 5.39            | 11.2        | 48.4               |

(EC = Energy Constraint)
