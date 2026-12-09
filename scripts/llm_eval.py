"""Evaluate one prompt variant of the Project 2 LLM (test: final prompt only)."""
from art_nlp.cli import main
from art_nlp.llm import Config, evaluate

main(Config, evaluate, "nlp-hs26-art-p2", Config.group)
