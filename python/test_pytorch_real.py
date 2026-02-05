import sys
import time
import numpy as np
import torch

from ui.snake_env import Game


def run(model_path: str, max_steps: int = 500, delay_ms: int = 50):
    print("--> Loading PyTorch model")
    try:
        model = torch.jit.load(model_path, map_location="cpu")
    except Exception as exc:
        print(f"Failed to load TorchScript model: {exc}")
        return

    model.eval()
    print("done")

    game = Game()
    state = game.get_state()

    print("--> Running real-time demo (pygame window)")
    print("Press close window button to exit.")

    steps = 0
    total_score = 0

    with torch.no_grad():
        while steps < max_steps:
            input_tensor = torch.from_numpy(state.reshape(1, 20)).float()
            q_values = model(input_tensor).numpy().squeeze()
            print(f"State {input_tensor}: Q-values = {q_values}")
            action = int(np.argmax(q_values))

            reward, done, score = game.play_step(action)
            state = game.get_state()
            total_score = score
            steps += 1

            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)

            if done:
                print(f"Game over at step {steps}, score={total_score}")
                game.reset()
                state = game.get_state()

    print(f"Finished. total steps={steps}, last score={total_score}")


def parse_args():
    model_path = "../model/model.pt"
    max_steps = 500
    delay_ms = 50

    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    if len(sys.argv) > 2:
        max_steps = int(sys.argv[2])
    if len(sys.argv) > 3:
        delay_ms = int(sys.argv[3])

    return model_path, max_steps, delay_ms


if __name__ == "__main__":
    model_path, max_steps, delay_ms = parse_args()
    run(model_path, max_steps=max_steps, delay_ms=delay_ms)
