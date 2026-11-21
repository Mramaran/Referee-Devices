"""Flower (flwr 1.44, Message API) version of the referee round engine.

``run_flower_simulation`` runs it in-process; ``server_app:app`` and ``client:app`` are the
components ``flwr run`` deploys (see ``scripts/flower_demo.md``).
"""
from referee.flower_app.simulation import LocalGrid, run_flower_simulation
from referee.flower_app.strategy import RefereeStrategy

__all__ = ["LocalGrid", "RefereeStrategy", "run_flower_simulation"]
