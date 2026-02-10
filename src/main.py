from training.train import train
from utils.config import load_config


def main() -> None:
    config = load_config("config/default.yaml")
    train(config)


if __name__ == "__main__":
    main()
