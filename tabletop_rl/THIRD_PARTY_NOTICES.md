# Third-party notices

Parts of this library are adapted from **RLCard** (<https://github.com/datamllab/rlcard>), a toolkit for
reinforcement learning in card games by the DATA Lab at Texas A&M University. Thank you to the RLCard authors and
to the projects RLCard itself builds on.

If you use these algorithms in research, please cite RLCard and the original algorithm papers listed below.

```bibtex
@inproceedings{zha2020rlcard,
  title={RLCard: A Platform for Reinforcement Learning in Card Games},
  author={Zha, Daochen and Lai, Kwei-Herng and Huang, Songyi and Cao, Yuanpu and Reddy, Keerthana and Vargas, Juan and Nguyen, Alex and Wei, Ruzhe and Guo, Junyu and Hu, Xia},
  booktitle={IJCAI},
  year={2020}
}
```

## Adapted files

Each adapted file keeps the original copyright lines and license notice in its header, and states what was
changed.

| file in this library | adapted from (RLCard) | license | copyright holders |
|---|---|---|---|
| `src/tabletop_rl/algos/dqn.py` | `rlcard/agents/dqn_agent.py` (itself derived from Denny Britz's [reinforcement-learning](https://github.com/dennybritz/reinforcement-learning/blob/master/DQN/dqn.py)) | MIT | Matthew Judell (2019); DATA Lab at Texas A&M University (2019); Denny Britz (2016) |
| `src/tabletop_rl/algos/nfsp.py` | `rlcard/agents/nfsp_agent.py` | Apache-2.0 | Matthew Judell (2019); DATA Lab at Texas A&M University (2019); DeepMind Technologies Ltd. (2019) |
| `src/tabletop_rl/algos/cfr.py` | `rlcard/agents/cfr_agent.py` | MIT (repository license) | DATA Lab at Texas A&M University (2019) |
| `src/tabletop_rl/algos/dmc.py` | `rlcard/agents/dmc_agent/trainer.py`, `utils.py`, `model.py` | Apache-2.0 | RLCard Team of Texas A&M University (2021); DouZero Team of Kwai (2021) |
| `src/tabletop_rl/nn/zoo/dmc_mlp.py` | `rlcard/agents/dmc_agent/model.py` (`DMCNet`) | Apache-2.0 | RLCard Team of Texas A&M University (2021); DouZero Team of Kwai (2021) |

### Adapted from OpenSpiel

Parts of this library are adapted from **OpenSpiel** (<https://github.com/google-deepmind/open_spiel>), DeepMind's
framework for reinforcement learning and search in games, under the Apache License 2.0. Each file keeps the original
copyright line and license notice in its header and lists what was changed.

| file in this library | adapted from (OpenSpiel) | license | copyright holders |
|---|---|---|---|
| `src/tabletop_rl/algos/policy_gradient.py` | `open_spiel/python/pytorch/policy_gradient.py`, `open_spiel/python/pytorch/losses/rl_losses.py` | Apache-2.0 | DeepMind Technologies Limited (2019) |
| `src/tabletop_rl/algos/boltzmann_dqn.py` | `open_spiel/python/pytorch/boltzmann_dqn.py` | Apache-2.0 | DeepMind Technologies Limited (2019) |
| `src/tabletop_rl/algos/mccfr.py` | `open_spiel/python/algorithms/mccfr.py`, `outcome_sampling_mccfr.py`, `external_sampling_mccfr.py` | Apache-2.0 | DeepMind Technologies Limited (2019) |
| `src/tabletop_rl/algos/deep_cfr.py` | `open_spiel/python/pytorch/deep_cfr.py` | Apache-2.0 | DeepMind Technologies Limited (2019) |
| `src/tabletop_rl/algos/escher.py` | `open_spiel/python/pytorch/escher.py` | Apache-2.0 | DeepMind Technologies Limited (2019) |

If you use these, please also cite OpenSpiel:

```bibtex
@article{LanctotEtAl2019OpenSpiel,
  title={{OpenSpiel}: A Framework for Reinforcement Learning in Games},
  author={Marc Lanctot and Edward Lockhart and Jean-Baptiste Lespiau and Vinicius Zambaldi and Satyaki Upadhyay and Julien P\'{e}rolat and Sriram Srinivasan and Finbarr Timbers and Karl Tuyls and Shayegan Omidshafiei and Daniel Hennes and Dustin Morrill and Paul Muller and Timo Ewalds and Ryan Faulkner and J\'{a}nos Kram\'{a}r and Bart De Vylder and Brennan Saeta and James Bradbury and David Ding and Sebastian Borgeaud and Matthew Lai and Julian Schrittwieser and Thomas Anthony and Edward Hughes and Ivo Danihelka and Jonah Ryan-Davis},
  journal={CoRR},
  volume={abs/1908.09453},
  year={2019},
  url={http://arxiv.org/abs/1908.09453}
}
```

OpenSpiel is also used **as a library** (the optional `open_spiel` package, Apache-2.0, not redistributed here):
`src/tabletop_rl/algos/spiel_cfr.py` runs its `CFRSolver`, `CFRPlusSolver` and `DCFRSolver` on a game compiled to
EFG, and `src/tabletop_rl/adapters/openspiel.py` wraps any `pyspiel` game as a tabletop-rl game.

Not adapted from RLCard or OpenSpiel, though inspired by their feature lists: the game protocol (`core/`), the
games in the repository's `games/` folder, the per-seat collector (`rollout/`), the opponent providers and the population league
(`opponents/`), the ratings (`arena/ratings.py`; the rating model follows Weng & Lin's published algorithm, with no
code taken from `openskill`), exact exploitability (`arena/exploitability.py`), PPO, A2C, MAPPO, MCTS and AlphaZero
(`search/`, `algos/alphazero.py`), tabular Q-learning, imitation learning and the minimax agent.

## License texts

- MIT, as distributed with RLCard: [`licenses/RLCard-MIT.txt`](licenses/RLCard-MIT.txt). The DQN file additionally
  carries the same MIT text with its own copyright lines in its header.
- Apache License 2.0: [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt). It applies to the Apache-2.0 files in
  the table above, as modified here. Their headers note the modifications, as section 4(b) of the license requires.

## Algorithm references

- **DQN:** Mnih et al., "Human-level control through deep reinforcement learning", *Nature* 2015; van Hasselt et al.,
  "Deep Reinforcement Learning with Double Q-learning", AAAI 2016.
- **NFSP:** Heinrich & Silver, "Deep Reinforcement Learning from Self-Play in Imperfect-Information Games",
  arXiv:1603.01121, 2016.
- **CFR:** Zinkevich et al., "Regret Minimization in Games with Incomplete Information", NeurIPS 2007; Lanctot et al.,
  "Monte Carlo Sampling for Regret Minimization in Extensive Games", NeurIPS 2009.
- **DMC / DouZero:** Zha et al., "DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning",
  ICML 2021.
- **QPG, RPG, RMPG:** Srinivasan et al., "Actor-Critic Policy Optimization in Partially Observable Multiagent
  Environments", NeurIPS 2018.
- **NeuRD:** Hennes et al., "Neural Replicator Dynamics", AAMAS 2020.
- **CFR+:** Tammelin, "Solving Large Imperfect Information Games Using CFR+", arXiv:1407.5042, 2014.
- **Discounted CFR:** Brown & Sandholm, "Solving Imperfect-Information Games via Discounted Regret Minimization",
  AAAI 2019.
- **NashConv:** Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning",
  NeurIPS 2017.
- **MCCFR:** Lanctot et al., "Monte Carlo Sampling for Regret Minimization in Extensive Games", NeurIPS 2009.
- **Deep CFR:** Brown et al., "Deep Counterfactual Regret Minimization", ICML 2019.
- **ESCHER:** McAleer et al., "ESCHER: Eschewing Importance Sampling in Games by Computing a History Value Function
  to Estimate Regret", ICLR 2023.
- **Boltzmann DQN:** as cited by OpenSpiel's implementation, arXiv:2102.01585.
- **Plackett–Luce ratings:** Weng & Lin, "A Bayesian Approximation Method for Online Ranking", JMLR 2011.
- **A2C:** Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning", ICML 2016.
- **PPO:** Schulman et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347, 2017.
- **MAPPO:** Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games", NeurIPS 2022.
- **AlphaZero:** Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go through
  self-play", *Science* 2018.
- **Gumbel MuZero / AlphaZero:** Danihelka et al., "Policy improvement by planning with Gumbel", ICLR 2022.
- **IS-MCTS:** Cowling, Powley & Whitehouse, "Information Set Monte Carlo Tree Search", IEEE TCIAIG 2012.
