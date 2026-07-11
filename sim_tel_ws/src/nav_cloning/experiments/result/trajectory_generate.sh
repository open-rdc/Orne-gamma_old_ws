set -e

for i in `seq 1 10`
do
    for epoch in `seq 10 10 100`
    do
        echo "$i回目のデータセット, エポック数: $epoch"
        python3 ../../scripts/result/trajectory_generate.py "$i" "$epoch"
    done
done
