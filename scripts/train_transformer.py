"""Train one Project 2 Transformer (random init or pretrained)."""
from art_nlp.cli import main
from art_nlp.transformer import Config, train

main(Config, train, "nlp-hs26-art-p2", Config.group)
