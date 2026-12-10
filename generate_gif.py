"""
Run a trained agent and save the game as a GIF.
Renders each frame as the same text grid you see in the terminal.
Usage: python generate_gif.py
"""

import os
import torch
import hydra
from PIL import Image, ImageDraw, ImageFont
from omegaconf import DictConfig
from hydra.utils import to_absolute_path

from environment import snake_environment
from agent import AgentCNN

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Try to use a monospace font, fall back to default
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 28)
except:
    font = ImageFont.load_default()


def board_to_text(env):
    grid = [['_' for _ in range(env.width)] for _ in range(env.height)]
    for x in range(env.width):
        for y in range(env.height):
            if (x, y) == env.snake.head:
                grid[y][x] = "X"
            elif (x, y) in env.snake.body:
                grid[y][x] = "O"
            elif (x, y) == env.fruit_pos:
                grid[y][x] = "F"
    return [' '.join(row) for row in grid]


def render_text_frame(env):
    """Render the board as a text image, like a terminal screenshot."""
    lines = board_to_text(env)
    text = '\n'.join(lines)

    # measure text size
    dummy = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    pad = 30
    img = Image.new("RGB", (text_w + pad * 2, text_h + pad * 2), (30, 30, 30))
    draw = ImageDraw.Draw(img)
    draw.text((pad, pad), text, fill=(220, 220, 220), font=font)

    return img


def run_and_save(agent, env, gif_path, frame_duration=100, attempts=100):
    """Play multiple games, keep the best, save as GIF."""
    agent.epsilon = 0
    agent.model.eval()
    best_score = -1
    best_frames = None

    with torch.no_grad():
        for attempt in range(attempts):
            env.reset()
            frames = [render_text_frame(env)]
            while not env.gameover:
                state = env.get_state()
                action = agent.get_action(state.unsqueeze(0))
                env.step(action)
                frames.append(render_text_frame(env))

            if env.snake.score > best_score:
                best_score = env.snake.score
                best_frames = frames
                print(f"New best: score={best_score}, frames={len(frames)}")

    print(f"\nBest score: {best_score}")
    os.makedirs(os.path.dirname(gif_path), exist_ok=True)
    best_frames[0].save(
        gif_path,
        save_all=True,
        append_images=best_frames[1:],
        duration=frame_duration,
        loop=0,
    )
    print(f"Saved to {gif_path}")


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    board_size = cfg.game.base_board_size
    model_path = os.path.join(to_absolute_path(cfg.paths.model_path), "best_model.pth")
    gif_path = to_absolute_path(f"assets/gifs/agent_{board_size}x{board_size}.gif")

    env = snake_environment(board_size, board_size)

    agent = AgentCNN(
        memory_length=cfg.agent.memory_length,
        gamma=cfg.agent.gamma,
        epsilon_decay=cfg.agent.epsilon_decay,
        learning_rate=cfg.agent.learning_rate,
        epsilon_min=cfg.agent.epsilon_end,
        in_channels=env.d_model,
        hidden_size=cfg.agent.hidden_size,
    )

    try:
        state_dict = torch.load(model_path, weights_only=True, map_location=device)
        agent.model.load_state_dict(state_dict)
        print(f"Loaded model from {model_path}")
    except FileNotFoundError:
        print(f"ERROR: Could not find model at {model_path}")
        return

    run_and_save(agent, env, gif_path, frame_duration=100, attempts=100)


if __name__ == "__main__":
    main()
