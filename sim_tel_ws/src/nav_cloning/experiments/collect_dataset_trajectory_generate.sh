set -e

for i in `seq 1 10`
do
  echo "$i回目のデータセット"
  python3 ../scripts/collect_dataset_trajectory_generate.py "$i"
done
