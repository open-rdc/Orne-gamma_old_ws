set -e

for i in `seq 1 10`
do
    echo "$i回目のデータセットの存在確認"
    python3 ../scripts/dataset_exist_check.py "$i"
done
