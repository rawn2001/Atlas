"""Préparation unique (import Kaggle, embeddings bge-m3, index, graphe, calibration, Neo4j) : python prepare_demo.py"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "src" / "webapp" / "prepare.py"), run_name="__main__")
