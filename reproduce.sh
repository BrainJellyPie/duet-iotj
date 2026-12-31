#!/usr/bin/env bash
# All computations in the order of their dependencies. Run from this folder after the data have been placed as described in README.md.
# A script that finds its result file in the cache skips the finished part, except for the evaluation scripts, which are quick.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
NETS='Deep clustering;Link classifier;Behavior cloning;Conv-TasNet;DPRNN;TF-GridNet;Graph Transformer'
TRACKERS='One resident;Nearest sensor;sMRT tracker;Markov, greedy;Hypothesis tracking;Factorial semi-Markov'
NEW=hh107,rw110,tm004,ihs06,ihs08,ihs09,mn83        # households with days that households.py does not split
OLD=hh121,rw104,mn50                                # households without such days

# 1. data
python prep_homes.py
python prep_real.py
python data.py

# 2. settings, chosen in the design homes (optional: the chosen values are in settings/)
if [ "$1" = settings ]; then
  python tune_classic.py
  for n in 'Deep clustering' 'Link classifier' 'Behavior cloning' 'Conv-TasNet' 'DPRNN' 'TF-GridNet' 'Graph Transformer' 'LSTM-PIT' 'SepFormer' 'S4 separator' 'Attractor network'; do python design.py "$n||800|2e-3|0" "$n||800|5e-3|0"; done
  python choose_lr.py
fi
python design.py 'Duet||1500|2e-3|0'
python mixcheck.py
python day.py 0 "${DUET_CACHE:-cache}/design/Duet_base_1500_2e-3_0.pt"

# 3. main comparison
for f in 0 1 2 3 4; do python run_all_duet_experiments.py homes $f 0 1500 "$TRACKERS;Duet;$NETS"; done
python run_all_duet_experiments.py apt 0 0 1500 "$TRACKERS;Duet;$NETS"
python run_all_duet_experiments.py sdw 0 0 1500 "Duet;$NETS"
for s in 1 2 3 4; do python run_all_duet_experiments.py apt 0 $s 1500 Duet; python run_all_duet_experiments.py sdw 0 $s 1500 Duet; done
python final_real.py

# 4. parts of Duet, simulated homes, certainty, changed conditions, whole days, counts, three residents
python ablate.py 0 1500 'link by link;no rhythm;no pair features;no ON time;no overlap;homes 5;homes 15'
python ablate.py 1 1500 'link by link;no rhythm;no pair features;no ON time;no overlap'
for f in 2 3 4; do python ablate.py $f 1500 'link by link'; done
python bayes.py 0 1500
python limit.py
python calib.py
for f in 0 1 2 3 4; do python robust.py $f; python day.py $f; done
python care.py
python trio.py 0 1200
python timing.py

# 5. households and sessions
python couples2.py label
python couples2.py run tulum 0 1
python households.py label
python households.py run $NEW,$OLD
python combine.py pairs
python combine.py h1
python combine.py homes
python combine.py ten hh107,rw110,ihs06,mn50,mn83
python farcheck.py
python realmix.py pairs
python realmix.py h1
python realmix.py h2
python realmix.py old $OLD
python realmix.py new $NEW

# 6. further tests
python further_tests.py labels
python further_tests.py decode
python further_tests.py time
for f in 0 1 2 3 4; do python further_tests.py solo $f; python alone.py $f; done
for p in apart factor decision pairs; do python reference_tests.py $p; done
python labeled_sessions.py
for k in 0 1 2; do python long_training.py onehome $k; done
python long_training.py linkcls
python long_training.py bylink
python long_training.py duet
python long_training.py realbylink tulum,$NEW,$OLD 0
python longer.py "$NETS" 3
python cloning_check.py
python rulecheck.py rule
python rulecheck.py variants
python rulecheck.py split 0 1

# 7. evaluation, tables, and figures
python variety.py
python realmore.py
python realeval.py
python strictrule.py
python link_training_eval.py
python jointshare.py
python session_counts.py
python bands.py test
python tables.py
python figure_data.py
for i in 1 2 3 4 5 6 7; do python figures/fig$i.py; done
