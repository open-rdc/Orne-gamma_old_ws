set -e

for i in `seq 1 10`
do
    rosclean purge -y
    for epoch in `seq 10 10 100`
    do
        echo "$i回目の試行, エポック数: $epochのモデル"
        roslaunch nav_cloning nav_cloning_test.launch num:="$i" epoch:="$epoch"
        # sleep 30
    done
done
