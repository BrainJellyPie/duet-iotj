# Duet

Code for the article on separating two residents in anonymous smart home logs. The network is trained with virtual couples, i.e., two overlaid days of a person who lives alone. This folder contains all scripts for the preprocessing, the training, the evaluation, the tables, and the figures. It contains no recordings, results, or trained weights.

All commands are run from this folder. A script finds the others by their file name, so the files have to stay together.

## 1. Environment

The results were computed with Python 3.13 on two cores of a 2.8 GHz processor with 16 GB of memory. A GPU is not needed, and the CPU version of PyTorch is sufficient.

```
python3.13 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

Two environment variables are optional:

| Variable | Meaning | Default |
|---|---|---|
| `DUET_DATA` | folder of the recordings | `data` in this folder |
| `DUET_CACHE` | folder for everything that the scripts write | `cache` in this folder |

`settings/` holds the values chosen in the 13 design homes: `classic_cfg.json` (trackers and semi-Markov model), `lr.json` (maximum learning rates), and `far.json` (constant for pairs of events that do not share a window in whole days). If `tune_classic.py` or `choose_lr.py` is run, its result in the cache takes the place of the file in `settings/`.

## 2. Input data

The recordings are public and have to be downloaded from their providers. The CASAS releases on Zenodo are licensed under CC BY 4.0.

| Source | File | Place |
|---|---|---|
| Zenodo 16343844, CASAS homes (raw) | `rawdata.zip` (1.5 GB) | `data/raw/rawdata.zip`, not unpacked |
| | `translatefiles.zip` | unpacked: `data/translate/*.translate` |
| Zenodo 15708568, CASAS homes (labeled) | `labeled_data.zip` | unpacked: `data/labeled/labeled/*.csv` |
| Zenodo 17180309, CASAS Tulum and Cairo | `new_labeled_data.zip` | unpacked: `data/acmt/tulum2.txt`, `data/acmt/cairo.txt` |
| Zenodo 15713378, sessions of two people | `adl_multipleresident.zip` | unpacked: `data/adlmr/adl_multipleresident/*.csv` |
| Zenodo 15717153, complex activities | `cognitive_assessment.zip` | unpacked: `data/single/cognitive_assessment/cognitive_assessment/data/*.txt` |
| Zenodo 15713190, interweaved activities | `adl_interweave.zip` | unpacked: `data/single/adl_interweave/adl_interweave/*.csv` |
| Zenodo 15712834, with and without errors | `adl_noerror.zip`, `adl_error.zip` | unpacked: `data/single/adl_noerror/adl_noerror/*.csv`, `data/single/adl_error/adl_error/*.csv` |
| SDHAR-HOME, doi 10.3390/s22218109, repository named in the article: https://github.com/raugom13/SDHAR-HOME-A-Sensor-Dataset-for-Human-Activity-Recognition-at-Home | folders `DAY_1` to `DAY_62` | `data/sdhar/DAY_1` to `data/sdhar/DAY_62`, each with `Movement`, `Contact`, `Vibration`, and `Presences` |

The archives of the CASAS releases contain the last folder of each path, for example `labeled/` or `adl_interweave/`. No file has to be edited or converted.

| Files | Format of a line | Used by |
|---|---|---|
| `rawdata/*.txt` in `rawdata.zip` | date, time, sensor, message, separated by white space | `prep_homes.py`, `households.py`, `rulecheck.py` |
| `*.translate` | sensor, room, and a more detailed room | `prep_homes.py` |
| `labeled/*.csv` | date, time, sensor, message, and, for marked events, the activity, for example `Phone="begin"` | `prep_homes.py`, `households.py`, `rulecheck.py` |
| `tulum2.txt`, `cairo.txt` | date, time, sensor, message, and, at its start and end, the activity with `begin` or `end` | `couples2.py` |
| `adl_multipleresident/*.csv` | date, time, sensor, message, number of the resident, and number of the task, where an event of both residents carries both pairs of numbers | `prep_real.py` |
| `cognitive_assessment/data/*.txt` | time, sensor, message | `prep_real.py` |
| other visits of single participants, `*.csv` | date, time, sensor, message | `prep_real.py` |
| `DAY_k/Movement`, `Contact`, `Vibration` | one CSV file for each sensor with the columns `time` (UTC) and `value`, `state`, or `vibration` | `prep_real.py` |
| `DAY_k/Presences/user1_presence.csv`, `user2_presence.csv` | columns `time` (UTC), `state` (room), and `distance` | `prep_real.py` |

## 3. Commands

`reproduce.sh` lists all commands in the order of their dependencies and runs them one after the other:

```
bash reproduce.sh             # with the values in settings/
bash reproduce.sh settings    # also repeats the choice of the settings
```

The whole sequence takes more than a day on one core. A part that has written its result file is skipped when the sequence is started again, except for the evaluation scripts, which need seconds to minutes. The main steps are as follows.

| Step | Commands | Output in `cache/` |
|---|---|---|
| 1. Data | `prep_homes.py`, `prep_real.py` | `homes.pkl`, `real_raw.pkl` |
| 2. Settings | `tune_classic.py`, `design.py`, `choose_lr.py`, `mixcheck.py`, `day.py 0 weights.pt` | `classic_cfg.json`, `lr.json`, `design/` |
| 3. Main comparison | `run_all_duet_experiments.py regime fold seed steps 'methods'`, `final_real.py` | `main/` (predictions and weights) |
| 4. Parts of Duet, simulated homes, certainty, changed conditions, whole days, counts, three residents | `ablate.py`, `bayes.py`, `limit.py`, `calib.py`, `robust.py`, `day.py`, `care.py`, `trio.py`, `timing.py` | `main/`, `bayes/`, `robust/`, `day/`, `trio/`, `calib.pkl`, `care.pkl`, `timing.pkl` |
| 5. Households and sessions | `couples2.py`, `households.py`, `combine.py`, `farcheck.py`, `realmix.py` | `couples2_tulum_0.pkl`, `extra/` |
| 6. Further tests | `further_tests.py`, `alone.py`, `reference_tests.py`, `labeled_sessions.py`, `long_training.py`, `longer.py`, `cloning_check.py`, `rulecheck.py` | `extra/` |
| 7. Evaluation | `variety.py`, `realmore.py`, `realeval.py`, `strictrule.py`, `link_training_eval.py`, `jointshare.py`, `session_counts.py`, `bands.py`, `tables.py`, `figure_data.py`, `figures/fig1.py` to `figures/fig7.py` | `extra/`, `tables/`; the figures are written to `figures/fig1.pdf` to `figures/fig7.pdf` |

To train and test Duet in one group of homes only, run step 1 and then

```
python run_all_duet_experiments.py homes 0 0 1500 Duet
```

which takes about 15 min for the training and the test and prints the mean ARI of the ten homes. `python chains.py` and `python trio.py check` compare the exact layer with the sum over all splits of short logs and need no data.

## 4. Division of the data and calculation of the scores

All divisions follow from fixed seeds in the code and do not need an additional file.

**Homes with one resident (`prep_homes.py`, `data.py`).** At most 75 days of each file are read, where the first week of the raw files is skipped. A day starts at 4:00 and needs at least 150 events, and the first 56 of these days are kept. Then, onsets within 5 s after the end of the previous event of the same sensor are merged, and days with fewer than 100 remaining events are removed. Homes with fewer than ten days are left out. `split_homes` divides the remaining 63 homes into 13 design homes and five groups of ten homes, and `python data.py` prints this division. The networks for a group are trained with the design homes and the other four groups.

**Virtual couples.** Two different days of a home are overlaid with a shift of up to 90 min. A window has 128 events, of which each day owns between 15% and 85%. In each of the 50 test homes, all methods are applied to the same 32 windows. A score is averaged over the windows of a home and then over the homes.

**Test apartment.** The 375 participants are divided into 285 for training, 30 for validation, and 60 for testing (`setup` in `run_all_duet_experiments.py`). The two visits of a virtual couple start within 5 min of each other, and at least 90% of the events of a window lie in the time in which both are in progress. Of the 26 sessions of two people, ten are used for development and 16 for testing (`DEV` and `TEST` in `pair_agreement.py`). The ARI is computed in all windows of 16 consecutive original events. Events of both participants are left out, and a window counts if at least eight other events remain and both participants are among them. The score is averaged over the windows of a session, for Duet over five trainings, and over the sessions.

**Household 1.** Of the 59 days with at least 150 events, the first of each group of three days is used for development (20 days) and the other 39 for testing. The networks are trained with all 63 homes after the replay with the timing of this household (`replay.py`), where each day owns between 10% and 90% of a window. The result of Duet is the mean of five trainings.

**Household 2.** `couples2.py` contains two definitions of the known sources. The narrower one (`days`), in which the event of the other resident also has to belong to an annotated activity, selects 91 days with known sources of both residents, which are split by all methods. The scores use the final definition (`days_wide`), under which 90 of these days have known sources of both residents. The final definition would provide such sources in 35 further days, which are not scored.

**Households 3 to 12.** `households.py run` selects up to 20 days with known sources, which are evenly spread in the recording. `realmix.py new` selects up to 20 further days in the same way. If a household has such further days (households 3, 6 to 10, and 12), only these are scored. Otherwise, the first ones are scored.

**Agreement in the households.** Pairs of events with known sources in different rooms are divided by the time between them (less than 1 min, 1 to 5 min). In households 2 to 12, both events have to belong to the same period of an activity. The agreement is the mean of the share of pairs of the same resident that are placed together and the share of pairs of different residents that are separated, where each share is computed from all days of a household. The five networks of the 50 homes are applied to the days of households 2 to 12 in turn.

**Training and decoding.** All networks of the main comparison are trained for 1500 steps with 16 windows each and the maximum learning rates in `settings/lr.json`. Duet draws 500 splits for a window, 300 for a real recording, and 200 for a whole day of a virtual couple. For real recordings, the semi-Markov model is added with the weight 0.3 (`realmix.py`), which is not the case for virtual couples.

**Statistics.** The units are the 50 homes, the 16 sessions, or the 12 households. Duet is compared with the twelve other methods by Wilcoxon signed-rank tests with Holm correction, and the 95% intervals are obtained by bootstrap resampling of the units.

## 5. Tables and figures

The tables of the supplementary material are named by their number alone.

| Article | Script |
|---|---|
| Table I | `prep_homes.py`, `prep_real.py`, `data.py`, `couples2.py label`, `households.py label` |
| Table II | `tables.py homes` (50 homes), `realeval.py` (sessions and households, `cache/tables/table2.tex`) |
| Figures 2 to 7 | `figure_data.py`, then `figures/fig2.py` to `figures/fig7.py`; Figure 1 is a schematic |
| Tables S-I to S-IV (divisions, rooms, dates) | `data.py` (homes), `setup` in `run_all_duet_experiments.py` (participants), `real.py` and `couples2.py` (rooms), `households.py run` and `realmix.py new` (days) |
| S-VI | `tune_classic.py`, `choose_lr.py`, `farcheck.py` (parameters) |
| S-VII | `realeval.py` (second row), `tables.py development` (last two rows); the first row belongs to networks that were trained without the rule that both visits overlap in time (`TOGETHER = {}` in `run_all_duet_experiments.py`), which `reproduce.sh` does not repeat |
| S-VIII | `combine.py pairs`, `combine.py h1`, `combine.py homes`, `mixcheck.py` |
| S-IX, S-XXI | `rulecheck.py`, `tables.py rule sources` |
| S-X to S-XIII, S-XV, S-XVII, S-XVIII | `realeval.py`; for virtual couples in S-XI, `reference_tests.py pairs` |
| S-XIV, S-XVI, S-XXII to S-XXVIII | `tables.py homes certainty traindata simulated decision ablation stress day counts` |
| S-XIX | `link_training_eval.py` |
| S-XX | `strictrule.py`, `tables.py subsets` |
| S-XXIX, S-XXX | `session_counts.py`, `bands.py test` |
| S-XXXI | `longer.py`, `long_training.py` |
| Section S-VIII, three residents | `trio.py` |
| Section S-IX-G, one resident at home | `alone.py`, `further_tests.py solo` |
| Section S-IX-H, computing time | `further_tests.py time` |
| Section S-X, joint activities | `jointshare.py` |

Every random choice has a fixed seed. Retrained networks can still differ slightly between processors and versions of the libraries, and the limits of the bootstrap intervals printed by `tables.py` can differ from the article in the last digit.

## 6. Files

| File | Content |
|---|---|
| `data.py` | overlay of two days, replay through a detector, succession statistic, features, division of the homes |
| `chains.py` | exact layer: sum over all splits, probabilities of the links, most probable split, draws, least expected error |
| `models.py` | network of Duet, link-by-link training, comparison networks |
| `classic.py` | trackers and the semi-Markov model of one resident |
| `lab.py` | scores, training loop, test windows |
| `replay.py` | replay of the training homes through the detectors of household 1 |
| `real.py`, `published.py`, `pair_agreement.py` | real recordings and their scores |

Names used in the code: *rhythm* stands for the succession statistics, *adlmr* for the sessions of two people, *sdhar* for household 1, *tulum* for household 2, `apt` and `sdw` for the networks of the test apartment and of household 1, *Hypothesis tracking*, *Factorial semi-Markov*, and *Markov, greedy* for the hypothesis tracker, the factorial model, and the greedy tracker, and *Graph Transformer* for the pair Transformer.

## 7. Third-party material

The figures use the typeface Inter, whose files in `figures/` are distributed under the SIL Open Font License (`figures/Inter_LICENSE.txt`). The comparison methods were implemented from their publications, which are cited in the article.
