[中文](README.md)

# NeowMind

NeowMind builds its own reinforcement learning agent for *Slay the Spire 2*: a headless host process loads the unmodified game installed on the user's machine, the training program trains with PyTorch, and the evaluation protocol and experiment design are published before formal training starts.

The project is at an early stage. The repository currently holds the project vocabulary (`GLOSSARY.md`), design decisions (`docs/adr/`), the tooling that checks the public boundary, and the headless host: a client drives the host over a protocol through whole runs (all three acts to victory, or until the character dies or the step limit is reached), the game record it leaves can be replayed byte for byte in a fresh process, and its observations pass the permutation check. The host design is described in [`docs/host-design.md`](docs/host-design.md). The recording mod used for lockstep comparison against the real game is in the repository too: it is loaded into the real game, only reads and never writes, and records the course of a run and the rule state at each comparison point; see [`docs/recorder.md`](docs/recorder.md). The host replays the same run from such a record and its rule state is compared with the real game's point by point; one command re-compares every stored record and leaves a pass record bound to the source and the assemblies, plus a coverage report (see the lockstep section of `docs/host-design.md`).

The training program now has the network's forward pass and the learner's computation: from the frames the host sends, the network computes a score for every candidate action and the 8 outputs of the value head, and the sampler can use a compiled forward pass; the learner computes rewards from the reward table, computes advantages and value-head targets along two chains, runs a batch's PPO weight updates and updates the averaged weights. The sampler and the learner are not yet connected into a training run. How the inputs are transformed, what the network looks like and how the learner updates it is described in [`docs/training-design.md`](docs/training-design.md).

## Relationship to Mega Crit

This project is not affiliated with Mega Crit and is not approved or endorsed by Mega Crit. *Slay the Spire 2* is a work of Mega Crit.

You need your own copy of the game to run this project: [Steam store page](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/). The repository contains no game files, decompiled code, art, audio or game text, and no compiled host or mod is published.

## License

The source code is released under the MIT License; see [`LICENSE`](LICENSE). The weights, evaluation results, game records and curve numbers published by this project are released under the MIT License as well.

Card IDs that appear in the source code, configuration, results or published files belong to Mega Crit and are not covered by the MIT License.

## Development

The training program side uses Python 3.14 and [uv](https://docs.astral.sh/uv/); the test command is `uv run pytest`.

The host side uses .NET, with the SDK version pinned in `host/global.json`. In the `host/` directory, run `dotnet build NeowMind.Host -c Release` to build and `dotnet test NeowMind.Host.Tests -c Release` to test. Both need the environment variable `NEOWMIND_GAME_DIR` set to the game directory of a local copy of game version `v0.111.1`; the host accepts only the copy whose main assembly hash matches and refuses to start otherwise.

The pre-commit check blocks assemblies, resource packs and files larger than 2 MiB. After cloning, run `git config core.hooksPath .githooks` in the repository root to enable it. The rules live in `tools/check_public_boundary.py`; it only looks at file type and size, so whether game content slipped in must be checked by hand before pushing.
