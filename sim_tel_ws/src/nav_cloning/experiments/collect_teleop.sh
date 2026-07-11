set -e

for i in `seq 1 10`
do
  rosclean purge -y
  echo "$i回目の試行"
  roslaunch nav_cloning nav_cloning_collect_teleop.launch num:="$i"
  sleep 30
done
