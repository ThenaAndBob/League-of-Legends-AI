# Solo-queue data: notes and open decisions

## To consider

- **Add Master tier.** `fetch_soloq.py` follows Challenger and Grandmaster players only (default
  `--tiers CHALLENGER,GRANDMASTER`). Adding Master (`--tiers CHALLENGER,GRANDMASTER,MASTER`) would give
  many more games, but at a lower average level, further from pro play. Worth testing: pre-train the
  draft model with and without Master games and compare on the same pro validation games.
