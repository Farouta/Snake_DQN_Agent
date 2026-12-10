# Snake DQN Agent

A reinforcement learning agent that learns to play Snake with a Deep Q-Network (DQN), written in PyTorch. It started as a simple MLP and is now a 5-layer CNN that fills the entire 5×5 board in about 58% of its games.

![The agent filling a 5×5 board](assets/gifs/5x5_solved.gif)

*`X` is the head, `O` the body and `F` the fruit.*

The project is still in development, and I'm experimenting with different architectures and training strategies.

## Results

Evaluation of the included model, `models/best_model.pth`, which was trained only on 5×5 boards. The agent plays without random exploration (ε = 0).

| Board | Games | Average score | Maximum score | Board filled | Hit body | Hit wall | Ran out of steps |
|-------|-------|---------------|---------------|--------------|----------|----------|------------------|
| 5×5   | 1,000 | 22.4          | 25            | 57.8%        | 27.7%    | 14.5%    | 0.0%             |
| 7×7   | 300   | 9.4           | 49            | 0.0%         | 30.0%    | 11.0%    | 59.0%            |
| 10×10 | 300   | 2.1           | 100           | 0.0%         | 0.0%     | 0.0%     | 100.0%           |

The score is the length of the snake. It starts at 2, and the maximum is the number of cells on the board.

## Quick Start

```bash
git clone https://github.com/Farouta/Snake_DQN_Agent.git
cd Snake_DQN_Agent
pip install -r requirements.txt

# Evaluate the included model on 5×5, 7×7 and 10×10 boards
python benchmark_testing.py

# Save a GIF of the best of 100 games to assets/gifs/agent_5x5.gif
python generate_gif.py

# Train a new agent
python train.py
```

Training and evaluation log to [Weights & Biases](https://wandb.ai/). To run them without an account, put `WANDB_MODE=disabled` in front of the command.

> **Note:** `train.py` overwrites `models/best_model.pth` and `models/latest_model.pth`. Back up the included model first, or save the new one elsewhere with `paths.model_path=my_models/`.

### Configuration

All hyperparameters are in [`conf/config.yaml`](conf/config.yaml) and managed with [Hydra](https://hydra.cc/). You can override any of them from the command line:

```bash
python train.py agent.learning_rate=0.0005 train.num_episodes=50000
python benchmark_testing.py benchmark.num_games=500
```

## How It Works

### State
The board is a one-hot encoded `W × H × 5` tensor:

| Channel | Meaning    |
|---------|------------|
| 0       | Empty cell |
| 1       | Snake head |
| 2       | Fruit      |
| 3       | Snake body |
| 4       | Snake tail |

### Actions
The agent chooses from 3 relative actions: go straight, turn right, or turn left. With relative directions, it can't reverse into itself.

### Rewards
| Event                                 | Reward |
|---------------------------------------|--------|
| Eating a fruit                        | +1.0   |
| Eating the last fruit (board filled)  | +2.0   |
| Dying (wall, body or out of steps)    | −1.0   |
| Moving closer to the fruit            | +0.01  |
| Moving away from the fruit            | −0.01  |

I added the small distance rewards because training was extremely slow at first with only the rewards for eating and dying. The agent had no signal to learn which direction to move in.

The snake starts with `W × H` steps and gets another `W × H` for each fruit, so it can't circle forever.

### Network
```
Input (W×H×5) → 5 × [Conv2d 3×3 → ReLU] → Global average pooling → Linear (556) → ReLU → Linear → 3 Q-values
```

The convolutional layers have 32, 64, 128, 128 and 128 filters, and the network has about 462,000 parameters. Because of the global average pooling, the same weights run on any board size.

### Training
| Parameter             | Value                                                  |
|-----------------------|--------------------------------------------------------|
| Games                 | 20,000                                                 |
| Optimizer             | Adam                                                   |
| Learning rate         | 0.001, halved when the loss stops improving            |
| Loss function         | Huber (SmoothL1)                                       |
| Discount factor (γ)   | 0.99                                                   |
| Exploration (ε)       | 1.0 to 0.01, multiplied by 0.995 after each update     |
| Replay memory         | 10,000 steps                                           |
| Batch size            | 256                                                    |
| Network update        | Every 4 steps                                          |
| Target network update | Every 512 games                                        |
| Gradient clipping     | max_norm = 1.0                                         |

* **Experience replay:** trains on random mini-batches of past steps, so that consecutive steps don't bias the updates.
* **Target network:** a copy of the Q-network, synced periodically, that keeps the target values stable.
* **ε-greedy exploration:** starts fully random and shifts toward the action with the highest Q-value.
* **Huber loss and gradient clipping:** limit the effect of large errors on the updates.

## How the Agent Evolved

### 1. Hand-crafted features (MLP)
The first version didn't see the board at all. It got 7 binary inputs: 3 for danger (left, right and ahead) and 4 for the direction of the fruit. This worked surprisingly well at finding the fruit, but the snake got stuck in repetitive patterns, following the edges and never learning more complex navigation.

### 2. Full board (MLP)
Next, I gave a 3-layer fully connected network the whole board, flattened into a 1D vector. It reached an average score of about 9.5 after 10,000 games on a 5×5 board.

### 3. Full board (CNN)
I then switched to a CNN to keep the 2D structure of the board. With 2 convolutional layers, the score peaked at about 10 and then dropped. With 5 layers, learning was more stable and the score still reached about 10 after 10,000 games.

### 4. Longer training
With 50,000 games, the 5-layer CNN learned to fill the whole board. The included model comes from this stage.

<details>
<summary>Training graphs</summary>

Each point is the average of 500 games on a 5×5 board. Scores aren't directly comparable between graphs, because earlier versions counted the score from 0 or 1 instead of 2, and some added 100 points for filling the board.

#### MLP, 10,000 games
<img src="assets/training_mlp_score.png" width="600" alt="Average score of the MLP">

#### CNN with 2 convolutional layers, 10,000 games
<img src="assets/training_cnn_2layer_dashboard.png" width="600" alt="Training dashboard of the 2-layer CNN">

#### CNN with 5 convolutional layers, 10,000 games
<img src="assets/training_cnn_5layer_dashboard.png" width="600" alt="Training dashboard of the 5-layer CNN">

#### CNN with 5 convolutional layers, 50,000 games
The green "Solved" bars are too high: the counter wasn't reset between batches, so they include wins from earlier batches. This is fixed in `train.py`.

<img src="assets/5x5_cnn_50k_training_dashboard.png" width="600" alt="Training dashboard of the 5-layer CNN over 50,000 games">

</details>

## Observations
* **Causes of death show progress.** Early on, the agent almost only dies by hitting walls. As it improves, it survives long enough to grow and run into itself instead.
* **Training for longer can backfire.** In [one run](assets/catastrophic_forgetting.png), the average score peaked after about 32,000 games, then fell back to the level of the first few thousand while the loss kept rising. This is why `train.py` saves the best model separately from the latest one.
* **Updating less often is fine.** Updating the network every 4 steps instead of every step made training much faster without hurting performance.
* **The agent doesn't generalize to larger boards yet.** The network runs on any board size, but what it learned on 5×5 doesn't carry over: on 10×10, it runs out of steps in every game.

## Project Structure
```
Snake_DQN_Agent/
├── conf/
│   └── config.yaml         # Hyperparameters (Hydra)
├── environment.py          # Snake game
├── q_network_model.py      # CNN
├── agent.py                # DQN agent
├── train.py                # Training
├── benchmark_testing.py    # Evaluation
├── generate_gif.py         # GIF of the trained agent
├── models/                 # Trained weights
├── assets/                 # Training graphs and GIFs
└── requirements.txt
```

## Roadmap
- [x] Gradient clipping
- [x] Huber loss
- [x] W&B integration with training dashboards
- [x] Hydra configuration
- [x] Fill the entire 5×5 board
- [ ] Larger boards (10×10, 15×15)
- [ ] Double DQN
- [ ] Dueling DQN
- [ ] Prioritized experience replay
- [ ] Hyperparameter tuning
- [ ] Multi-agent mode: two competing snakes on one board
