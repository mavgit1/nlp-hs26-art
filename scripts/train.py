"""Train one Project 1 model (word embeddings or RNN)."""
from art_nlp.cli import main
from art_nlp.training import Config, train

main(Config, train, "nlp-hs26-art-p1", lambda cfg: f"{cfg.model}-{cfg.format}")
